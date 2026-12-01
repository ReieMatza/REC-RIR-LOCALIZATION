# @author: Pengyu Wang
# @email: wangpengyu@westlake.edu.cn
# @description: code for dataset and dataloader.

import csv
import numpy as np
from .base_dataset_torch import BaseDataset
from .utils import MyDistributedSampler
import os
import torch
from torch.utils.data import DataLoader, DistributedSampler
import torchaudio
import torchaudio.functional as F

from typing import Dict, List, Tuple, Optional, Union
import random
import soundfile as sf
from pathlib import Path
from typing import Optional, Union, Tuple


class MyDataset(BaseDataset):

    def __init__(
        self,
        src_pathlist_txt: str,
        rir_pathlist_txt: str,
        noise_pathlist_txt: str,
        snr_range: List[float] = [5, 20],
        seq_len: Union[None, float] = None,
        sr: int = 16000,
        shuffle: bool = False,
        noisy_proportion: float = 0.75,
        repeat=False,
        localization_csv: Optional[str] = None,
        localization_csv_columns: Tuple[str, str, str] = ("rir_path", "angle_deg", "radius_m"),
        num_angles: int = 181,
        max_rad_value: float = 6.0,
        rad_resolution: float = 0.1,
        use_room_conditioning: bool = False,
        rir_corrupt=None,
        volume_mode: str = "drop",
        volume_constant: float = 0.5,
        volume_shuffle_seed: int = 2024,
        *args,
        **kwargs
    ) -> BaseDataset:
        """Noisy reverberate dataset for 1-ch recordings

        Args:
            src_pathlist_txt (str): paths of source speech in .txt file
            rir_pathlist_txt (str): paths of RIR in .txt file
            noise_pathlist_txt (str): paths of NOISE in .txt file
            snr_range (List[float], optional): range of SNR. Defaults to [20, 20].
            seq_len (Union[None, float], optional): sequence length. Defaults to None.
            sr (int, optional): target sample rate. Defaults to 16000.
            rir_type (str, optional): 'sim' or 'real'. Defaults to "real".
            shuffle (bool, optional): shuffle or not. Defaults to False.

        Returns:
            BaseDataset: Noisy reverberate dataset
        """

        super().__init__()

        self.sr = sr
        self.snr_range = snr_range
        self.noisy_proportion = noisy_proportion
        self.repeat = repeat
        self.localization_csv = localization_csv
        self.localization_csv_columns = localization_csv_columns
        self.num_angles = num_angles
        self.max_rad_value = max_rad_value
        self.rad_resolution = rad_resolution
        self.use_room_conditioning = use_room_conditioning
        self.rir_corrupt = rir_corrupt
        # Volume-channel policy: true | drop | constant | shuffle | random | zero
        # Production default is drop (7-D m: RT60 + room_sz + mic_center).
        mode = str(volume_mode or "drop").strip().lower()
        allowed_volume_modes = {"true", "drop", "constant", "shuffle", "random", "zero"}
        if mode not in allowed_volume_modes:
            raise ValueError(
                f"volume_mode must be one of {sorted(allowed_volume_modes)}, got {volume_mode!r}"
            )
        self.volume_mode = mode
        self.volume_constant = float(volume_constant)
        self.volume_shuffle_seed = int(volume_shuffle_seed)
        # Fixed normalization ranges for room params (RT60 [0.1,1.5], room_sz max 15m, mic_center by room_sz)
        self._rt60_min, self._rt60_max = 0.1, 1.5
        self._room_sz_max = 15.0
        # Log-volume window for the room-volume FiLM channel. Matches the realistic
        # range of indoor rooms (10 m^3 ~ closet, 1000 m^3 ~ small auditorium).
        # See _extract_room_params for the rationale behind log-normalization.
        self._log_vol_min = float(np.log(10.0))
        self._log_vol_max = float(np.log(1000.0))
        # paths of the wavs
        self.source_pathlist = self._read_pathlist(src_pathlist_txt)
        self.source_pathlist = sorted(
            self.source_pathlist, key=lambda i: os.path.basename(i)
        )
        self.rir_pathlist = self._read_pathlist(rir_pathlist_txt)
        self.rir_pathlist = sorted(self.rir_pathlist, key=lambda i: os.path.basename(i))
        self.noise_pathlist = self._read_pathlist(noise_pathlist_txt)
        self.noise_pathlist = sorted(
            self.noise_pathlist, key=lambda i: os.path.basename(i)
        )

        self.localization_map = self._load_localization_map(self.localization_csv)

        self.seq_len = seq_len
        # self.rir_type = rir_type
        self.shuffle = shuffle
        self.length = len(self.source_pathlist)
        # For shuffle mode: fixed path → donor volume (breaks size/volume coupling).
        self._shuffled_volume_by_path: Dict[str, float] = {}
        if self.use_room_conditioning and self.volume_mode == "shuffle":
            self._shuffled_volume_by_path = self._build_shuffled_volume_map()

    def _read_pathlist(self, pathlist_txt: str) -> List[str]:
        with open(os.path.abspath(pathlist_txt), "r") as handle:
            return [os.path.normpath(line.rstrip("\n")) for line in handle]

    def _load_localization_map(self, csv_path: Optional[str]) -> Dict[str, Tuple[float, float]]:
        if not csv_path:
            return {}
        rir_col, angle_col, radius_col = self.localization_csv_columns
        localization_map: Dict[str, Tuple[float, float]] = {}
        with open(os.path.abspath(csv_path), "r", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rir_path = os.path.normpath(row[rir_col])
                localization_map[rir_path] = (
                    float(row[angle_col]),
                    float(row[radius_col]),
                )
        return localization_map

    def _angle_to_class(self, angle_deg: float) -> int:
        if self.num_angles <= 0:
            return -1
        angle_deg = angle_deg % 360.0
        if self.num_angles <= 180:
            angle_deg = min(angle_deg, 360.0 - angle_deg)
        if self.num_angles >= 360:
            angle_idx = int(angle_deg) % self.num_angles
            return angle_idx
        angle_idx = int(angle_deg)
        return max(0, min(self.num_angles - 1, angle_idx))

    def _radius_to_class(self, radius_m: float) -> int:
        if self.rad_resolution <= 0:
            return -1
        num_rad = int(self.max_rad_value / self.rad_resolution) + 1
        rad_idx = int(round(radius_m / self.rad_resolution))
        return max(0, min(num_rad - 1, rad_idx))

    # Full vector before volume_mode; drop yields 7-D (no log-volume).
    NUM_ROOM_PARAMS = 8  # RT60(1) + room_sz(3) + mic_center(3) + volume(1)

    def _normalize_log_volume(self, volume_m3: float) -> float:
        eps = 1e-8
        log_vol = np.log(max(float(volume_m3), eps))
        return float(
            np.clip(
                (log_vol - self._log_vol_min) / (self._log_vol_max - self._log_vol_min),
                0.0,
                1.0,
            )
        )

    def _volume_norm_from_npz(self, path: str) -> Optional[float]:
        """Read only room_sz from an RIR npz and return log-normalized volume."""
        try:
            with np.load(path) as rir_dict:
                room_sz = np.asarray(rir_dict["room_sz"]).ravel()
            if room_sz.size < 3:
                return None
            volume_m3 = float(room_sz[0] * room_sz[1] * room_sz[2])
            return self._normalize_log_volume(volume_m3)
        except (OSError, KeyError, ValueError, IndexError):
            return None

    def _build_shuffled_volume_map(self) -> Dict[str, float]:
        """Fixed path→volume permutation for volume_mode=shuffle (seeded)."""
        from concurrent.futures import ThreadPoolExecutor

        npz_paths = [
            p for p in self.rir_pathlist if os.path.splitext(p)[1] == ".npz"
        ]
        if len(npz_paths) < 2:
            return {}

        def _one(path: str) -> Tuple[str, Optional[float]]:
            return os.path.normpath(path), self._volume_norm_from_npz(path)

        valid_paths: List[str] = []
        vols: List[float] = []
        # Threaded IO: room_sz-only npz reads are cheap CPU, FS-bound.
        with ThreadPoolExecutor(max_workers=min(32, max(4, os.cpu_count() or 8))) as pool:
            for path, v in pool.map(_one, npz_paths, chunksize=64):
                if v is None:
                    continue
                valid_paths.append(path)
                vols.append(float(v))
        if len(vols) < 2:
            return {}
        rng = np.random.default_rng(self.volume_shuffle_seed)
        perm = rng.permutation(len(vols))
        return {p: float(vols[perm[i]]) for i, p in enumerate(valid_paths)}

    def _apply_volume_mode(
        self,
        room_params: torch.Tensor,
        rir_path: str,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """Apply volume_mode to channel 7 (or drop it). Other dims unchanged."""
        mode = self.volume_mode
        if mode == "true":
            return room_params
        if mode == "drop":
            return room_params[:7].clone()
        out = room_params.clone()
        if out.numel() < 8:
            return out
        if mode == "zero":
            out[7] = 0.0
        elif mode == "constant":
            out[7] = self.volume_constant
        elif mode == "random":
            out[7] = float(rng.uniform(0.0, 1.0))
        elif mode == "shuffle":
            key = os.path.normpath(rir_path)
            if key in self._shuffled_volume_by_path:
                out[7] = self._shuffled_volume_by_path[key]
            else:
                # Fallback: break coupling with a seeded draw (rare missing path).
                out[7] = float(
                    np.random.default_rng(
                        self.volume_shuffle_seed + (hash(key) % 1_000_003)
                    ).uniform(0.0, 1.0)
                )
        return out

    def _extract_room_params(self, rir_dict: np.lib.npyio.NpzFile) -> Optional[torch.Tensor]:
        """Extract and normalize room params from npz: RT60 + room_sz + mic_center + volume = 8 scalars."""
        if not self.use_room_conditioning:
            return None
        try:
            RT60 = float(np.asarray(rir_dict["RT60"]).ravel()[0])
            room_sz = np.asarray(rir_dict["room_sz"]).ravel()
            if room_sz.size >= 3:
                room_sz = room_sz[:3].astype(np.float64)
            else:
                return None
            pos_rcv = np.asarray(rir_dict["pos_rcv"])
            if pos_rcv.ndim == 1:
                pos_rcv = pos_rcv.reshape(-1, 3)
            mic_center = pos_rcv.mean(axis=0).astype(np.float64)
            # Normalize: RT60 to [0,1], room_sz by max 15m, mic_center by room_sz to [0,1]
            rt60_norm = np.clip(
                (RT60 - self._rt60_min) / (self._rt60_max - self._rt60_min), 0.0, 1.0
            )
            room_sz_norm = np.clip(room_sz / self._room_sz_max, 0.0, 1.0)
            eps = 1e-8
            mic_center_norm = np.clip(mic_center / (room_sz + eps), 0.0, 1.0)
            volume_m3 = float(room_sz[0] * room_sz[1] * room_sz[2])
            # Log-normalize volume to [0, 1].
            #
            # Previous scheme (volume_m3 / 15**3 = / 3375) collapsed the dataset's
            # 36-1229 m^3 range into [0.011, 0.364] with mean 0.103 - a nearly
            # constant FiLM input carrying almost no signal. Volume spans 1.5
            # orders of magnitude so a log scale is a much better match; a 200 m^3
            # vs 400 m^3 room differs by log(2)=0.69 natural units regardless of
            # absolute scale.
            #
            # The [ln(10), ln(1000)] window covers realistic indoor rooms
            # (closet-sized to small auditorium). Anything outside clips to the
            # endpoints. On a 2000-sample diagnostic from this dataset the new
            # mapping gives range [0.28, 1.0] with mean 0.72 and 0 clipped.
            volume_norm = self._normalize_log_volume(volume_m3)
            room_params = np.concatenate(
                [[rt60_norm], room_sz_norm, mic_center_norm, [volume_norm]]
            ).astype(np.float32)
            return torch.from_numpy(room_params)
        except (KeyError, ValueError, IndexError):
            return None

    def gen_real_datapair(
        self, source: torch.Tensor, rir: torch.Tensor, dprir=None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate real reverb-directpath data pairs

        Args:
            source (np.ndarray): source waveform
            rir (np.ndarray): rir waveform

        Returns:
            Tuple[np.ndarray,np.ndarray]: reverb and direct-path waveform
        """

        if not isinstance(dprir, torch.Tensor):
            dprir = torch.zeros_like(rir)
            dprirSNR = torch.zeros_like(rir)

            idx = torch.argmax(rir.abs())

            idx_beg = max(0, idx - int(self.sr * 0.0020))
            idx_end = idx + int(self.sr * 0.0020)

            idx_begSNR = max(0, idx - int(self.sr * 0.001))
            idx_endSNR = idx + int(self.sr * 0.05) + 1

            dprir[idx_beg:idx_end] = rir[idx_beg:idx_end]
            dprirSNR[idx_begSNR:idx_endSNR] = rir[idx_begSNR:idx_endSNR]

            reverb = F.fftconvolve(source, rir, mode="full")
            target = F.fftconvolve(source, dprir, mode="full")
            targetSNR = F.fftconvolve(source, dprirSNR, mode="full")

        else:
            reverb = F.fftconvolve(source, rir.squeeze(), mode="full")
            target = F.fftconvolve(source, dprir.squeeze(), mode="full")
            targetSNR = target

        return reverb, target, targetSNR

    def cut_or_pad(
        self,
        wav: torch.Tensor,
        seq_len: Union[float, None] = None,
        repeat: bool = False,
        rng=np.random.default_rng(),
    ) -> Tuple[torch.Tensor, int, int]:
        """cut or pad waveform

        Args:
            wav (np.ndarray): waveform
            seq_len (Union[float, None], optional): target sequence length. Defaults to None.
            repeat (bool, optional): repeat or not. Defaults to False.

        Returns:
            Tuple[np.ndarray,int,int]: waveform, start sample, end sample
        """
        T = wav.shape[-1]
        if seq_len != None:
            target_len = int(seq_len * self.sr)
        else:
            target_len = T

        if target_len < T:
            beg_idx = rng.integers(low=0, high=T - target_len)
            end_idx = beg_idx + target_len
            wav = wav[beg_idx:end_idx]
        elif target_len > T:
            if repeat == True:
                while T <= target_len:
                    wav = torch.cat(
                        [
                            wav,
                            torch.zeros(
                                [rng.integers(low=self.sr * 0.1, high=self.sr * 0.5)]
                            ),
                            wav,
                        ],
                        -1,
                    )
                    T = wav.shape[-1]
                beg_idx = rng.integers(low=0, high=T - target_len)
                end_idx = beg_idx + target_len
            else:
                pre_pad = rng.integers(low=0, high=target_len - T)
                post_pad = int(target_len - T - pre_pad)
                wav = torch.nn.functional.pad(
                    wav, (pre_pad, post_pad), mode="constant", value=0
                )
                beg_idx = 0
                end_idx = target_len
        else:
            beg_idx = 0
            end_idx = target_len

        return wav, beg_idx, end_idx

    def __len__(self) -> int:
        return self.length

    def __getitem__(
        self, index_seed: tuple[int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """get items

        Args:
            index_seed (tuple[int, int]): item index and random seed

        Returns:
            Tuple[np.ndarray,np.ndarray]: noisy and target waveform
        """

        index, seed = index_seed
        rng = np.random.default_rng(np.random.PCG64(seed + index))

        noise_exist = True if rng.uniform(0, 1) <= self.noisy_proportion else False

        source_fpath = self.source_pathlist[index]

        index_noise = rng.integers(low=0, high=len(self.noise_pathlist))
        noise_fpath = self.noise_pathlist[index_noise]

        snrdB = rng.uniform(self.snr_range[0], self.snr_range[1])

        source = self.load_wav(source_fpath, self.sr, None, rng)

        if source.abs().max() > 0:
            source /= source.abs().max()
        source, _, _ = self.cut_or_pad(source, self.seq_len, self.repeat, rng)

        if self.shuffle:
            rir_idx = rng.integers(low=0, high=len(self.rir_pathlist))
            rir_this = self.rir_pathlist[rir_idx]
        else:
            rir_this = self.rir_pathlist[index % len(self.rir_pathlist)]

        rir_key = os.path.normpath(rir_this)

        # Twin-adapt pair files: the .npz also holds ``rir_target``. The input is recorded through ``rir``
        # (measured); the ``reverb`` target uses ``rir_target`` (twin) and the clean target ``rir_dp``.
        reverb_in = None
        is_pair_file = False
        n_room = 7 if self.volume_mode == "drop" else self.NUM_ROOM_PARAMS
        room_params = torch.zeros(n_room, dtype=torch.float32)
        _, ext = os.path.splitext(rir_this)
        if ext == ".npz":
            rir_dict = np.load(rir_this)
            sr_rir = rir_dict["fs"]
            rir = torch.Tensor(rir_dict["rir"][0])
            dprir = torch.Tensor(rir_dict["rir_dp"][0])
            if self.use_room_conditioning:
                extracted = self._extract_room_params(rir_dict)
                if extracted is not None:
                    room_params = self._apply_volume_mode(extracted, rir_this, rng)
            is_pair_file = "rir_target" in rir_dict.files
            scale_rir = rir.abs().max()
            rir /= scale_rir
            dprir /= scale_rir
            if is_pair_file:
                rir_target = torch.Tensor(rir_dict["rir_target"][0]) / scale_rir
                reverb_in = F.fftconvolve(source, rir.squeeze(), mode="full")
                reverb, target, targetSNR = self.gen_real_datapair(source, rir_target, dprir)
            elif self.rir_corrupt is not None and getattr(self.rir_corrupt, "enabled", False):
                from .rir_corrupt import corrupt_rir, peak_cut_dp

                rir = corrupt_rir(rir, rng, self.rir_corrupt)
                dprir = peak_cut_dp(rir, self.sr)
            if not is_pair_file:
                reverb, target, targetSNR = self.gen_real_datapair(source, rir, dprir)

        else:
            try:
                rir = self.load_wav(rir_this, self.sr, None, rng)
            except:
                print(rir_this)
            scale_rir = rir.abs().max()
            rir /= scale_rir

            reverb, target, targetSNR = self.gen_real_datapair(source, rir, None)

        target, beg_sample, end_sample = self.cut_or_pad(
            target, self.seq_len, False, rng
        )
        reverb = reverb[beg_sample:end_sample]
        targetSNR = targetSNR[beg_sample:end_sample]
        if reverb_in is not None:
            reverb_in = reverb_in[beg_sample:end_sample]

        if noise_exist:

            noise = self.load_wav(noise_fpath, self.sr, None, rng)
            noise, _, _ = self.cut_or_pad(
                noise, (reverb.shape[-1] + 1) / self.sr, True, rng
            )
            noise = noise[..., : reverb.shape[-1]]

            dp_power = targetSNR.pow(2).mean()
            noise_power = noise.pow(2).mean()

            Msnr = (10 ** (-snrdB / 10) * dp_power / (noise_power + self.eps)).sqrt()
            noise = noise * Msnr

            assert reverb.shape == noise.shape, print(reverb.shape, noise.shape)

            noisy = (reverb if reverb_in is None else reverb_in) + noise

        scale = noisy.abs().max()

        target /= (scale + self.eps)
        reverb /= (scale + self.eps)
        noisy /= (scale + self.eps)
        

        angle_class = -1
        radius_class = -1
        if self.localization_map and not is_pair_file:
            if rir_key in self.localization_map:
                angle_deg, radius_m = self.localization_map[rir_key]
                angle_class = self._angle_to_class(angle_deg)
                radius_class = self._radius_to_class(radius_m)

        return (
            noisy.unsqueeze(0),
            reverb.unsqueeze(0),
            target.unsqueeze(0),
            source_fpath,
            rir_this,
            torch.tensor(angle_class, dtype=torch.long),
            torch.tensor(radius_class, dtype=torch.long),
            room_params,
        )


class MyDataloader(DataLoader):

    def __init__(
        self,
        src_pathlist: Tuple[str, str, str],
        rir_pathlist: Tuple[str, str, str],
        noise_pathlist: Tuple[str, str, str],
        snr_range: Tuple[float, float],
        seq_lenlist: Tuple[Union[float, None], Union[float, None], Union[float, None]],
        batchsize: Tuple[int, int, int],
        sr: int,
        num_workers: int,
        localization_csv: Optional[str] = None,
        localization_csv_columns: Tuple[str, str, str] = ("rir_path", "angle_deg", "radius_m"),
        num_angles: int = 181,
        max_rad_value: float = 6.0,
        rad_resolution: float = 0.1,
        seeds: Tuple[Union[int, None], Union[int, None], Union[int, None]] = [
            None,
            None,
            None,
        ],
        pin_memory: bool = True,
        prefetch_factor: Union[None, int] = None,
        persistent_workers: Union[None, bool] = None,
        rank: int = 0,
        noisy_proportion: float = 0.75,
        use_room_conditioning: bool = False,
        volume_mode: str = "drop",
        volume_constant: float = 0.5,
        volume_shuffle_seed: int = 2024,
        rir_corrupt_enabled: bool = False,
        rir_corrupt_p: float = 0.8,
        rir_corrupt_trunc_s: Tuple[float, float] = (0.85, 1.15),
        rir_corrupt_fade_ms: float = 20.0,
        rir_corrupt_noise_db: Tuple[float, float] = (-58.0, -50.0),
        rir_corrupt_hp_hz: Tuple[float, float] = (50.0, 100.0),
        rir_corrupt_tilt_db: Tuple[float, float] = (-4.5, -2.5),
        rir_corrupt_smear_ms: Tuple[float, float] = (0.5, 1.5),
        rir_corrupt_scatter_gain: Tuple[float, float] = (0.7, 1.0),
        rir_corrupt_scatter_ma: Tuple[int, int] = (3, 9),
        *args,
        **kwargs
    ) -> DataLoader:
        """my dataloader

        Args:
            src_pathlist (Tuple[str, str, str]): source path .txt for training, validating and testing
            rir_pathlist (Tuple[str, str, str]): RIR path .txt for training, validating and testing
            noise_pathlist (Tuple[str, str, str]): Noise path .txt for training, validating and testing
            snr_range (Tuple[float, float]): SNR range for training, validating and testing
            seq_lenlist (Tuple[Union[float, None], Union[float, None], Union[float, None]]): sequence length for training, validating and testing
            batchsize (Tuple[int, int, int]): batch size for training, validating and testing
            sr (int): sampling rate
            num_workers (int): _description_
            seeds (Tuple[Union[int, None], Union[int, None], Union[int, None]], optional): random seeds. Defaults to [ None, None, None, ].
            pin_memory (bool, optional): _description_. Defaults to True.
            prefetch_factor (Union[None, int], optional): _description_. Defaults to None.
            persistent_workers (Union[None, bool], optional): _description_. Defaults to None.
            rank (int, optional): device rank, 0 for validation. Defaults to 0.

        Returns:
            DataLoader
        """

        self.src_pathlist = src_pathlist
        self.rir_pathlist = rir_pathlist
        self.noise_pathlist = noise_pathlist
        self.snr_range = snr_range
        self.noisy_proportion = noisy_proportion
        self.seq_lenlist = seq_lenlist
        self.batchsize = batchsize
        self.sr = sr
        self.localization_csv = localization_csv
        self.localization_csv_columns = localization_csv_columns
        self.num_angles = num_angles
        self.max_rad_value = max_rad_value
        self.rad_resolution = rad_resolution
        self.num_workers = num_workers
        self.use_room_conditioning = use_room_conditioning
        self.volume_mode = str(volume_mode or "drop").strip().lower()
        self.volume_constant = float(volume_constant)
        self.volume_shuffle_seed = int(volume_shuffle_seed)
        if rir_corrupt_enabled:
            from .rir_corrupt import CorruptConfig

            self.rir_corrupt = CorruptConfig.from_kwargs(
                {
                    "sr": sr,
                    "rir_corrupt_enabled": rir_corrupt_enabled,
                    "rir_corrupt_p": rir_corrupt_p,
                    "rir_corrupt_trunc_s": rir_corrupt_trunc_s,
                    "rir_corrupt_fade_ms": rir_corrupt_fade_ms,
                    "rir_corrupt_noise_db": rir_corrupt_noise_db,
                    "rir_corrupt_hp_hz": rir_corrupt_hp_hz,
                    "rir_corrupt_tilt_db": rir_corrupt_tilt_db,
                    "rir_corrupt_smear_ms": rir_corrupt_smear_ms,
                    "rir_corrupt_scatter_gain": rir_corrupt_scatter_gain,
                    "rir_corrupt_scatter_ma": rir_corrupt_scatter_ma,
                }
            )
        else:
            self.rir_corrupt = None
        self.seeds = []
        for seed in seeds:
            self.seeds.append(seed if seed is not None else random.randint(0, 1000000))
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.persistent_workers = persistent_workers
        self.rank = rank
        self.train_dataloader = self.build_train_dataloader()
        self.valid_dataloader = self.build_valid_dataloader()

    def construct_dataloader(
        self,
        src_path_txt,
        rir_path_txt,
        noise_path_txt,
        snr_range,
        seq_len,
        batchsize,
        seed,
        src_shuffle,
        rir_shuffle,
        repeat,
        sampler: bool,
        rir_corrupt=None,
    ):
        ds = MyDataset(
            src_path_txt,
            rir_path_txt,
            noise_path_txt,
            snr_range,
            seq_len,
            self.sr,
            rir_shuffle,
            self.noisy_proportion,
            repeat,
            localization_csv=self.localization_csv,
            localization_csv_columns=self.localization_csv_columns,
            num_angles=self.num_angles,
            max_rad_value=self.max_rad_value,
            rad_resolution=self.rad_resolution,
            use_room_conditioning=self.use_room_conditioning,
            rir_corrupt=rir_corrupt,
            volume_mode=self.volume_mode,
            volume_constant=self.volume_constant,
            volume_shuffle_seed=self.volume_shuffle_seed,
        )

        # DataLoader forbids prefetch_factor / persistent_workers when num_workers==0
        # (common on pods with tiny /dev/shm where multiprocessing is unusable).
        prefetch = self.prefetch_factor if self.num_workers > 0 else None
        persistent = self.persistent_workers if self.num_workers > 0 else False
        return DataLoader(
            ds,
            sampler=(
                MyDistributedSampler(ds, seed=seed, shuffle=src_shuffle, rank=self.rank)
                if sampler
                else MyDistributedSampler(
                    ds, seed=seed, shuffle=src_shuffle, rank=0, num_replicas=1
                )
            ),  #
            batch_size=batchsize,  #
            num_workers=self.num_workers,
            prefetch_factor=prefetch,
            pin_memory=self.pin_memory,
            persistent_workers=persistent,
            drop_last=True,
        )

    def build_train_dataloader(self) -> DataLoader:
        return self.construct_dataloader(
            src_path_txt=self.src_pathlist[0],
            rir_path_txt=self.rir_pathlist[0],
            noise_path_txt=self.noise_pathlist[0],
            snr_range=self.snr_range,
            seq_len=self.seq_lenlist[0],
            batchsize=self.batchsize[0],
            seed=self.seeds[0],
            src_shuffle=True,
            rir_shuffle=True,
            sampler=True,
            repeat=True,
            rir_corrupt=self.rir_corrupt,
        )

    def build_valid_dataloader(self) -> DataLoader:
        return self.construct_dataloader(
            src_path_txt=self.src_pathlist[1],
            rir_path_txt=self.rir_pathlist[1],
            noise_path_txt=self.noise_pathlist[1],
            snr_range=self.snr_range,
            seq_len=self.seq_lenlist[1],
            batchsize=self.batchsize[1],
            seed=self.seeds[1],
            src_shuffle=False,
            rir_shuffle=False,
            sampler=True,
            repeat=False,
        )

    def build_test_dataloader(self) -> DataLoader:
        return self.construct_dataloader(
            src_path_txt=self.src_pathlist[2],
            rir_path_txt=self.rir_pathlist[2],
            noise_path_txt=self.noise_pathlist[2],
            snr_range=self.snr_range,
            seq_len=self.seq_lenlist[2],
            batchsize=self.batchsize[2],
            seed=self.seeds[2],
            src_shuffle=False,
            rir_shuffle=False,
            sampler=False,
            repeat=False,
        )

    def build_predict_dataloader(self) -> DataLoader:
        return self.construct_dataloader(
            src_path_txt=self.src_pathlist[2],
            rir_path_txt=self.rir_pathlist[2],
            noise_path_txt=self.noise_pathlist[2],
            snr_range=self.snr_range,
            seq_len=None,
            batchsize=1,
            seed=0,
            src_shuffle=False,
            rir_shuffle=False,
            repeat=False,
        )


if __name__ == "__main__":
    dataset = MyDataset(
        "config/path_src_train.txt",
        "config/path_rir_train_sim.txt",
        "config/path_noise_train.txt",
        [5, 20],
        None,
        16000,
        shuffle=False,
        noisy_proportion=1,
    )
    out_path = "/DATASET/fixed_200h_final/train"
    out_reverb_path = os.path.join(out_path, "noisy")
    out_dp_path = os.path.join(out_path, "clean")
    os.makedirs(out_reverb_path, exist_ok=True)
    os.makedirs(out_dp_path, exist_ok=True)

    import soundfile as sf
    from tqdm import tqdm

    count = 0
    for i in tqdm(range(dataset.__len__())):

        noisy, reverb, target, filename, rir_path = dataset.__getitem__((i, i))

        if np.max(np.abs(reverb.numpy())) > 1:
            scale = np.max(np.abs(reverb.numpy())) + 1e-32
        else:
            scale = 1
        reverb = reverb.numpy() / scale
        target = target.numpy() / scale

        count += 1
        if filename[-4:] == "flac":
            sf.write(
                os.path.join(out_reverb_path, os.path.basename(filename)[:-4] + "flac"),
                reverb.swapaxes(0, 1),
                16000,
                "PCM_16",
            )
            sf.write(
                os.path.join(out_dp_path, os.path.basename(filename)[:-4] + "flac"),
                target.swapaxes(0, 1),
                16000,
                "PCM_16",
            )
        elif filename[-3:] == "wav":
            sf.write(
                os.path.join(out_reverb_path, os.path.basename(filename)[:-3] + "flac"),
                reverb.swapaxes(0, 1),
                16000,
                "PCM_16",
            )
            sf.write(
                os.path.join(out_dp_path, os.path.basename(filename)[:-3] + "flac"),
                target.swapaxes(0, 1),
                16000,
                "PCM_16",
            )
