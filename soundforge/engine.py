#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SoundForge v3.5 Cinema-Grade Unified — 错位真录音配方 / 真实IR卷积 / 环境互动微声 / 动态扫频M-S / 物理回退统一引擎 (Opus 5.5 Tool Use & Advanced Mathematical Acoustics Engine)
================================================================================
面向 Opus 5.5 智能体调用的生产级 AI 电影音效生成、动作识别、三维空间声学与音画同步工具库。

v2.0 核心物理声学与架构升级：
1. 底层物理 DSP 算子 (`DSPPrimitives`)：
   - 新增 Voss-McCartney / 频域精确塑形 $1/f$ 粉红噪声与 $1/f^2$ 布朗噪声，消除白噪声“塑料电子感”。
   - 连续重叠相加 (Overlap-Add) 时变共振峰滤波，彻底消除分块滤波边界相位跳变与咔哒伪影。
   - 欧拉-伯努利梁 (Euler-Bernoulli Beam) 刀剑碰撞色散啾声 (Dispersion Chirp)、双生简并模态拍频 (Twin-Mode Beating) 与赫兹接触 (Hertzian Contact) 刚度非线性包络。
   - Stick-Slip（粘滑摩擦）微观脉冲序列合成（用于真实拔剑刮擦、皮革绷紧、木弓弯曲）。
2. 视觉理解与多阶段微时序编排 (`SoundDirector`, `SoundLayerComposer`, `ActionPhaseDetection`)：
   - 将单一动作自动拆解并编排为横跨 8 个动作阶段的毫秒级多事件声音簇（预备握柄 → 蓄力衣料绷紧 → 加速破风 → 接触瞬态 → 冲击低频 → 碎屑散落 → 恢复收势）。
   - AI 声音导演 (`SoundDirector`) 动态分析场景动作密度，在重击/爆炸前自动注入“心理声学微留白 (Pre-Impact Acoustic Vacuum)”，增强动态对比。
3. 全覆盖动作拟音 (`WeaponSoundEngine`, `FootstepEngine`, `ClothSoundEngine`, `BodyImpactEngine`)：
   - 武器支持拔剑、收剑、挥砍、刺击、格挡碰撞、弓箭拉弦与离弦 (`bow_draw`/`arrow_release`)、武器掉落多次几何弹跳 (`weapon_drop`)。
   - 脚步升级为“三段式生物力学步态模型”（Heel Strike 脚跟触地 → Midfoot Roll 足弓挤压 → Toe-Off 前掌蹬地），并针对水面气泡 (Minnaert Resonance)、雪地冰晶挤压、碎石颗粒簇专门建模。
   - 独立 `BodyImpactEngine` 支持拳击 (`punch`)、踢击 (`kick`)、身体撞击 (`body_impact`)、跌倒翻滚 (`object_fall`/`roll`) 的皮肉脆响、胸腔共鸣 (90~130Hz) 与护甲散落。
4. 电影级冲击与 Friedlander 激波爆炸 (`ImpactCore`, `ExplosionEngine`, `EnergySoundEngine`)：
   - `ImpactCore` 支持前置反向吸音 (Reverse Suction Lead-in)、次谐波下潜饱和及 6 层独立权重调节。
   - `ExplosionEngine` 引入真实 Friedlander 冲击波超压曲线、近场非线性空气激波撕裂 (Crack)、先导大地地震波 (Seismic Pre-Rumble) 与建筑结构次生坍塌。
5. 三维双耳空间声学 (`SpatialSoundCore`, `DistanceAudioModel`, `EnvironmentReverb`, `DopplerEngine`, `OcclusionEngine`)：
   - 频率相关双耳头部阴影效应 (Head-Shadowing HRTF Approximation：高频受头颅遮蔽衰减显著，低频绕射) + 亚采样分数延迟线连续 ITD。
   - 早期几何反射抽头 + 解相关丝绒/指数扩散网络 (Decorrelated Diffuse Reverb Tail)，支持 0.3s~3.5s 真实空间混响与可选物理声速传播延迟 ($d / 343\\text{ m/s}$)。
6. ITU-R BS.1770-4 K-Weighting 响度、7 频段防掩蔽与频谱闪避混音 (`FrequencyManagement`, `DynamicMixingAndLoudness`)：
   - 双级 K-Weighting（+4dB 头模高架 + RLB 高通）与门限积分 LUFS 测量，频谱选择性闪避消除背景低频抽吸感。
7. 14 项 SoundQA 全面检测、局部热修复、参考音频特征匹配 (`ReferenceSoundMatcher`) 与 8 大 Opus 5.5 工具接口。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
import math
import os
import re
import uuid
import wave
import struct
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

# ============================================================================
# Advanced Mathematical Physics & Computational Acoustics Core (v2.1 Integrated)
# ============================================================================
HAS_MATH_PHYSICS = True

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SoundForge Advanced Mathematical Physics & Computational Acoustics Engine
========================================================================
7 大顶尖数学物理模型库：
1. Timoshenko-Ehrenfest 梁色散与 Duffing 非线性几何大挠度模态耦合振动
2. Hunt-Crossley 非线性弹塑性迟滞耗散接触力学
3. Ffowcs Williams-Hawkings (FW-H) 紧致偶极子气动声学破风模型
4. Burgers 方程非线性波形陡化与 Rankine-Hugoniot 弱激波 N 波演化
5. Biot-Tolstoy-Medwin (BTM) 棱边解析时域绕射与 3 阶高阶 Ambisonics (HOA)
6. Prosperetti-Minnaert 多气泡非线性脉动与 Weibull-Poisson 颗粒雪崩点过程
7. Wasserstein-1D 最优传输距离特征匹配与保辛几何变奏积分器
"""



try:
    from scipy import signal as sp_signal
    HAS_SCIPY = True
except ImportError:
    sp_signal = None
    HAS_SCIPY = False

SPEED_OF_SOUND = 343.0  # m/s (20°C 干燥空气)
AIR_DENSITY = 1.204     # kg/m^3
AIR_NONLINEARITY_BETA = 1.20  # (gamma + 1) / 2 for air


# ============================================================================
# 1. Timoshenko-Ehrenfest 梁色散修正与 Duffing 非线性模态振子
# ============================================================================

class TimoshenkoNonlinearModalEngine:
    """
    Timoshenko-Ehrenfest 梁高频剪切波速饱和约束 + Duffing 几何非线性大挠度模态耦合：
    - 消除欧拉-伯努利梁相速度无限发散导致的虚假高频毛刺与电子合成感。
    - 模拟初段强撞击产生的张力硬化瞬时降频（Duffing Downward Pitch Glide）与双生模态拍频。
    """

    @staticmethod
    def compute_timoshenko_dispersion_modes(
        base_modes_hz: List[float],
        base_gains: List[float],
        shear_rotary_factor: float = 0.08,
        cutoff_freq_hz: float = 9500.0,
    ) -> Tuple[List[float], List[float]]:
        corrected_modes: List[float] = []
        corrected_gains: List[float] = []
        for f0, g0 in zip(base_modes_hz, base_gains):
            ratio = f0 / max(100.0, cutoff_freq_hz)
            corr_factor = 1.0 / math.sqrt(1.0 + shear_rotary_factor * (ratio ** 2))
            f_corr = f0 * corr_factor
            g_corr = g0 * (corr_factor ** 0.5)
            corrected_modes.append(f_corr)
            corrected_gains.append(g_corr)
        return corrected_modes, corrected_gains

    @staticmethod
    def synthesize_timoshenko_modal_response(
        num_samples: int,
        sample_rate: int,
        modes_hz: List[float],
        mode_gains: List[float],
        decay_s: float,
        impact_energy: float = 0.85,
        shear_rotary_factor: float = 0.08,
        duffing_hardening: float = 0.18,
        beating_hz: float = 5.5,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(42)
        t = np.arange(num_samples, dtype=np.float32) / sample_rate
        out = np.zeros(num_samples, dtype=np.float32)

        corr_modes, corr_gains = TimoshenkoNonlinearModalEngine.compute_timoshenko_dispersion_modes(
            modes_hz, mode_gains, shear_rotary_factor=shear_rotary_factor
        )

        duffing_tau = max(0.008, min(0.045, decay_s * 0.12))
        nonlinear_amp_envelope = np.exp(-t / duffing_tau).astype(np.float32) * impact_energy
        freq_glide_curve = np.sqrt(1.0 + 0.75 * duffing_hardening * (nonlinear_amp_envelope ** 2)).astype(np.float32)

        for idx, (f0, g0) in enumerate(zip(corr_modes, corr_gains)):
            if f0 >= 0.48 * sample_rate:
                continue
            mode_decay = max(0.015, decay_s / (1.0 + 0.35 * (idx ** 1.1)))
            damping_env = np.exp(-t / mode_decay).astype(np.float32)

            inst_freq = f0 * freq_glide_curve
            base_phase = np.cumsum(2.0 * math.pi * inst_freq / sample_rate) + rng.uniform(0.0, 2.0 * math.pi)

            if beating_hz > 0.4 and idx < 4:
                beat_df = beating_hz * (1.0 + 0.22 * idx) * rng.uniform(0.85, 1.15)
                phase_split = base_phase + 2.0 * math.pi * beat_df * t + rng.uniform(0.0, math.pi)
                mode_wave = 0.60 * np.sin(base_phase) + 0.40 * np.sin(phase_split)
            else:
                mode_wave = np.sin(base_phase)

            out += g0 * damping_env * mode_wave.astype(np.float32)

        return out


# ============================================================================
# 2. Hunt-Crossley 非线性耗散接触力学模型
# ============================================================================

class HuntCrossleyContactEngine:
    """
    Hunt-Crossley 非线性弹塑性接触力学模型：
    F_N(delta, dot_delta) = K * delta^n * (1 + 1.5*(1-e)/(e*v0) * dot_delta)
    """

    @staticmethod
    def simulate_contact_force_pulse(
        num_samples: int,
        sample_rate: int,
        approach_velocity: float = 10.0,
        contact_stiffness_k: float = 2.5e7,
        restitution_coeff: float = 0.75,
        hardness: float = 0.90,
        mass_kg: float = 1.5,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(77)
        dt = 1.0 / sample_rate
        e = max(0.15, min(0.98, restitution_coeff))
        v0 = max(0.5, approach_velocity)
        damping_factor = 1.5 * (1.0 - e) / (e * v0)

        delta = 0.0
        v_rel = v0
        force_profile: List[float] = []

        sub_steps = 8
        dt_sub = dt / sub_steps

        in_contact = False
        max_substeps = max(64, int(0.02 * sample_rate * sub_steps))

        for step in range(max_substeps):
            for _ in range(sub_steps):
                if not in_contact:
                    delta += v_rel * dt_sub
                    if delta > 0.0:
                        in_contact = True
                else:
                    n_exponent = 1.5
                    f_elastic = contact_stiffness_k * (max(0.0, delta) ** n_exponent)
                    f_total = max(0.0, f_elastic * (1.0 + damping_factor * v_rel))
                    accel = -f_total / max(0.1, mass_kg)
                    v_rel += accel * dt_sub
                    delta += v_rel * dt_sub
                    if delta <= 0.0:
                        delta = 0.0
                        break
            if in_contact:
                f_e = contact_stiffness_k * (max(0.0, delta) ** 1.5)
                f_cur = max(0.0, f_e * (1.0 + damping_factor * v_rel))
                force_profile.append(f_cur)
                if delta <= 0.0 and len(force_profile) > 4:
                    break

        f_arr = np.array(force_profile, dtype=np.float32)
        if len(f_arr) == 0 or np.max(f_arr) < 1e-9:
            return np.zeros(num_samples, dtype=np.float32)

        f_norm = f_arr / np.max(f_arr)
        pulse_len = min(num_samples, len(f_norm))
        out = np.zeros(num_samples, dtype=np.float32)
        out[:pulse_len] = f_norm[:pulse_len]

        roughness_burst = rng.standard_normal(pulse_len).astype(np.float32) * (0.35 * hardness)
        out[:pulse_len] = np.maximum(0.0, out[:pulse_len] * (1.0 + roughness_burst))
        return out


# ============================================================================
# 3. Ffowcs Williams-Hawkings (FW-H) 紧致偶极子气动声学破风模型
# ============================================================================

class FWHAeroacousticWhooshEngine:
    """
    Ffowcs Williams-Hawkings (FW-H) 紧致偶极子声学类比：
    p'(x, t) = (1 / 4*pi*c0*r) * (r_vec . dF/dt) / r
    根据武器/肢体速度变化率与卡门涡脱落升力波动，生成具备真实 8 字形空间偶极指向性与切风声压翻转的破风声。
    """

    @staticmethod
    def synthesize_fwh_dipole_whoosh(
        num_samples: int,
        sample_rate: int,
        velocity_profile: np.ndarray,
        blade_length_m: float = 1.15,
        blade_width_m: float = 0.045,
        observer_angle_rad: float = 0.0,  # 0 为正对刃面 (最大辐射)，pi/2 为平行切面 (零辐射点)
        strouhal_number: float = 0.21,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(101)
        if num_samples < 32:
            return np.zeros(num_samples, dtype=np.float32)

        v = np.interp(np.linspace(0, 1, num_samples), np.linspace(0, 1, len(velocity_profile)), velocity_profile).astype(np.float32)
        v = np.maximum(0.1, v)

        # 卡门涡街脱落特征频率 f_shed(t) = St * v(t) / d
        f_shed = np.clip(strouhal_number * v / max(0.01, blade_width_m), 40.0, 0.45 * sample_rate)
        phase_shed = np.cumsum(2.0 * math.pi * f_shed / sample_rate)

        # 升力系数波动 (包含基频与二次谐波)
        c_lift = (0.75 * np.sin(phase_shed) + 0.25 * np.sin(2.0 * phase_shed + 0.35)).astype(np.float32)

        # 升力脉动 F_L(t) = 0.5 * rho * v^2 * Area * C_L
        area = blade_length_m * blade_width_m
        force_lift = 0.5 * AIR_DENSITY * (v ** 2) * area * c_lift

        # 偶极子辐射声压正比于升力变化率 dF/dt
        d_force_dt = np.gradient(force_lift, 1.0 / sample_rate).astype(np.float32)

        # 偶极方向性因子 cos(theta)
        dipole_directivity = math.cos(observer_angle_rad)

        # 宽带附面层微观湍流 (Boundary layer turbulent stress)
        turb_noise = rng.standard_normal(num_samples).astype(np.float32)
        spec = np.fft.rfft(turb_noise)
        freqs = np.fft.rfftfreq(num_samples, 1.0 / sample_rate)
        mid_f = float(np.mean(f_shed))
        turb_filter = np.exp(-((freqs - mid_f) / max(60.0, 0.35 * mid_f)) ** 2).astype(np.float32)
        shaped_turb = np.fft.irfft(spec * turb_filter, n=num_samples).astype(np.float32)

        # 归一化基底
        std_d = float(np.std(d_force_dt))
        norm_dipole = (d_force_dt / max(1e-6, std_d)) * dipole_directivity
        std_t = float(np.std(shaped_turb))
        norm_turb = (shaped_turb / max(1e-6, std_t)) * (v / max(1.0, np.max(v)))

        envelope = np.maximum(0.0, np.sin(np.linspace(0, math.pi, num_samples, dtype=np.float32))) ** 1.8
        combined = (0.85 * norm_dipole + 0.15 * norm_turb) * envelope
        return np.tanh(combined * 1.15).astype(np.float32)


# ============================================================================
# 4. Burgers 方程非线性波形陡化与 Rankine-Hugoniot 激波前沿
# ============================================================================

class BurgersNonlinearShockEngine:
    """
    非线性声学 Burgers 陡化波形演化与 Rankine-Hugoniot 弱激波形成：
    大振幅爆破与冲击波正压区传播相速度加快 c(p) = c0 + beta/(rho0*c0)*p，
    通过时域保辛坐标拉伸变换模拟超声速激波撕裂 N 波与远场耗散。
    """

    @staticmethod
    def apply_burgers_shock_steepening(
        signal: np.ndarray,
        sample_rate: int,
        peak_overpressure_kpa: float = 45.0,
        propagation_distance_m: float = 8.0,
    ) -> np.ndarray:
        n = len(signal)
        if n < 32:
            return signal
        p_peak = float(np.max(np.abs(signal)))
        if p_peak < 1e-5:
            return signal

        norm_p = signal / p_peak

        # 声学马赫数与非线性激波距离参数: M_p = Delta_P / (rho0 * c0^2)
        rho0_c0_sq = AIR_DENSITY * (SPEED_OF_SOUND ** 2)  # ~ 1.417e5 Pa
        mach_acoustic = (max(1.0, peak_overpressure_kpa) * 1000.0) / rho0_c0_sq

        # 激波位移尺度 (无量纲畸变距离 sigma ~ beta * M_p * k * x)
        # 为避免网格翻转折叠并保证 Rankine-Hugoniot 单调性，将最大位移约束在上升沿时宽的 40% 以内
        shift_scale = min(float(n) * 0.12, (AIR_NONLINEARITY_BETA * mach_acoustic * propagation_distance_m / SPEED_OF_SOUND) * sample_rate * 0.5)
        dt_shift_samples = norm_p * shift_scale

        orig_indices = np.arange(n, dtype=np.float32)
        # 正压区传播速度快，坐标向前推移
        deformed_indices = orig_indices - dt_shift_samples

        # 保辛单调化处理 (保证激波面单值性，对应 Rankine-Hugoniot 间断捕捉)
        for i in range(1, n):
            if deformed_indices[i] <= deformed_indices[i - 1]:
                deformed_indices[i] = deformed_indices[i - 1] + 1e-4

        steepened = np.interp(orig_indices, deformed_indices, signal).astype(np.float32)

        # 激波前沿间断伴随的高频空气微撕裂 (Shock Front Air Crack)
        grad = np.abs(np.gradient(steepened))
        shock_front_indicator = grad > (np.mean(grad) + 2.0 * np.std(grad))
        if np.any(shock_front_indicator):
            crack_noise = np.random.default_rng(99).standard_normal(n).astype(np.float32)
            steepened += 0.22 * crack_noise * shock_front_indicator.astype(np.float32)

        peak_val = float(np.max(np.abs(steepened)))
        if peak_val > 1e-6:
            steepened = steepened * (p_peak / peak_val)
        return np.tanh(steepened * 1.08).astype(np.float32)
# ============================================================================
# 5. Biot-Tolstoy-Medwin (BTM) 棱边解析时域绕射与 3 阶 HOA
# ============================================================================

class SpatialAcousticDiffractionHOA:
    """
    Biot-Tolstoy-Medwin (BTM) 解析时域棱边绕射 + 3 阶高阶 Ambisonics (HOA) 球谐渲染：
    """

    @staticmethod
    def compute_btm_edge_diffraction_ir(
        sample_rate: int,
        dist_source_edge_m: float = 1.8,
        dist_edge_receiver_m: float = 2.2,
        wedge_exterior_angle_rad: float = 1.5 * math.pi,
        ir_length_samples: int = 256,
    ) -> np.ndarray:
        r_s = max(0.2, dist_source_edge_m)
        r_r = max(0.2, dist_edge_receiver_m)
        nu = math.pi / wedge_exterior_angle_rad
        dt = 1.0 / sample_rate

        ir = np.zeros(ir_length_samples, dtype=np.float32)

        t0 = (r_s + r_r) / SPEED_OF_SOUND
        for i in range(ir_length_samples):
            t = t0 + (i + 1) * dt
            arg = (SPEED_OF_SOUND ** 2 * t ** 2 - (r_s ** 2 + r_r ** 2)) / (2.0 * r_s * r_r)
            if arg > 1.0:
                eta = math.acosh(arg)
                sinh_eta = math.sinh(eta)
                if sinh_eta > 1e-5:
                    beta_d = math.sin(nu * math.pi) / (math.cosh(nu * eta) - math.cos(nu * math.pi))
                    amp = -(SPEED_OF_SOUND * nu / (2.0 * math.pi * r_s * r_r * sinh_eta)) * beta_d
                    ir[i] = amp

        peak = float(np.max(np.abs(ir)))
        if peak > 1e-6:
            ir = (ir / peak) * 0.45
        return ir

    @staticmethod
    def encode_3rd_order_hoa(
        mono_signal: np.ndarray,
        azimuth_deg: float,
        elevation_deg: float,
    ) -> np.ndarray:
        theta = math.radians(azimuth_deg)
        phi = math.radians(elevation_deg)

        cos_p = math.cos(phi)
        sin_p = math.sin(phi)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        y = np.zeros(16, dtype=np.float32)
        y[0] = 1.0
        y[1] = cos_p * sin_t
        y[2] = sin_p
        y[3] = cos_p * cos_t
        y[4] = math.sqrt(3.0) * cos_p * sin_p * sin_t
        y[5] = math.sqrt(3.0) * sin_p * cos_p * cos_t
        y[6] = 0.5 * (3.0 * (sin_p ** 2) - 1.0)
        y[7] = math.sqrt(1.5) * (cos_p ** 2) * math.sin(2.0 * theta)
        y[8] = math.sqrt(1.5) * (cos_p ** 2) * math.cos(2.0 * theta)
        y[9] = math.sqrt(5.0 / 8.0) * (cos_p ** 3) * math.sin(3.0 * theta)
        y[10] = math.sqrt(15.0) * (cos_p ** 2) * sin_p * math.sin(2.0 * theta)
        y[11] = math.sqrt(3.0 / 8.0) * cos_p * (5.0 * (sin_p ** 2) - 1.0) * sin_t
        y[12] = 0.5 * sin_p * (5.0 * (sin_p ** 2) - 3.0)
        y[13] = math.sqrt(3.0 / 8.0) * cos_p * (5.0 * (sin_p ** 2) - 1.0) * cos_t
        y[14] = math.sqrt(15.0) * (cos_p ** 2) * sin_p * math.cos(2.0 * theta)
        y[15] = math.sqrt(5.0 / 8.0) * (cos_p ** 3) * math.cos(3.0 * theta)

        return mono_signal[:, None] * y[None, :]

    @staticmethod
    def decode_hoa_to_binaural(hoa_channels: np.ndarray) -> np.ndarray:
        binaural = np.zeros((hoa_channels.shape[0], 2), dtype=np.float32)
        w = hoa_channels[:, 0]
        y = hoa_channels[:, 1]
        x = hoa_channels[:, 3]
        z = hoa_channels[:, 2]

        # SoundForge 空间坐标系: x < 0 为左侧 (负方位角), x > 0 为右侧 (正方位角)
        left = 0.707 * w + 0.5 * x - 0.65 * y + 0.35 * z
        right = 0.707 * w + 0.5 * x + 0.65 * y + 0.35 * z
        binaural[:, 0] = left
        binaural[:, 1] = right
        return binaural


# ============================================================================
# 6. Prosperetti 气泡非线性脉动与 Weibull-Poisson 颗粒雪崩
# ============================================================================

class GranularMultiphaseAcousticEngine:
    """
    Prosperetti 气泡非线性脉动方程 + Weibull-Poisson 颗粒雪崩点过程：
    """

    @staticmethod
    def simulate_prosperetti_bubble_pulse(
        num_samples: int,
        sample_rate: int,
        radius_mm: float = 2.5,
        depth_m: float = 0.08,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(55)
        dt = 1.0 / sample_rate
        r0 = max(0.0005, radius_mm * 0.001)

        p0 = 101325.0 + 998.0 * 9.81 * depth_m
        gamma = 1.4
        rho_water = 998.0
        f0 = (1.0 / (2.0 * math.pi * r0)) * math.sqrt(3.0 * gamma * p0 / rho_water)
        f0 = min(f0, 0.44 * sample_rate)

        damping = 0.045 + 0.008 * (f0 / 1000.0)
        dur_samples = min(num_samples, int(0.08 * sample_rate))
        t = np.arange(dur_samples, dtype=np.float32) * dt

        inst_freq = f0 * (1.0 + 0.28 * np.exp(-t / 0.015))
        phase = np.cumsum(2.0 * math.pi * inst_freq * dt)

        decay_env = np.exp(-2.0 * math.pi * f0 * damping * t).astype(np.float32)
        bubble_pressure = np.sin(phase) * decay_env

        out = np.zeros(num_samples, dtype=np.float32)
        out[:dur_samples] = bubble_pressure
        return out

    @staticmethod
    def simulate_weibull_granular_avalanche(
        num_samples: int,
        sample_rate: int,
        num_grains: int = 35,
        weibull_shape_k: float = 1.65,
        weibull_scale_tau: float = 0.065,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(66)
        out = np.zeros(num_samples, dtype=np.float32)

        event_times = rng.weibull(weibull_shape_k, num_grains) * weibull_scale_tau
        event_times = np.clip(event_times, 0.0, num_samples / sample_rate * 0.85)

        amplitudes = (rng.pareto(1.8, num_grains) + 1.0) ** (-0.75)

        for t_ev, amp in zip(event_times, amplitudes):
            pos = int(t_ev * sample_rate)
            grain_dur = int(rng.uniform(0.003, 0.018) * sample_rate)
            if pos < num_samples and grain_dur > 8:
                g_len = min(num_samples - pos, grain_dur)
                t_g = np.linspace(0, 1, g_len, dtype=np.float32)
                pulse = np.maximum(0.0, np.sin(math.pi * t_g)) ** 1.5 * rng.standard_normal(g_len).astype(np.float32)
                out[pos:pos + g_len] += amp * pulse

        return out


# ============================================================================
# 7. Wasserstein-1D 最优传输距离与保辛变奏积分器
# ============================================================================

class WassersteinOptimalTransportMatcher:
    """
    1D Wasserstein-1 距离最优传输频谱匹配器：
    """

    @staticmethod
    def compute_wasserstein_1d_spectral_distance(
        audio_ref: np.ndarray,
        audio_synth: np.ndarray,
        sample_rate: int = 48000,
    ) -> float:
        n_ref = len(audio_ref)
        n_syn = len(audio_synth)
        if n_ref == 0 or n_syn == 0:
            return 1.0

        spec_ref = np.abs(np.fft.rfft(audio_ref))
        spec_syn = np.abs(np.fft.rfft(audio_synth, n=n_ref))

        sum_ref = np.sum(spec_ref) + 1e-12
        sum_syn = np.sum(spec_syn) + 1e-12

        cdf_ref = np.cumsum(spec_ref / sum_ref)
        cdf_syn = np.cumsum(spec_syn / sum_syn)

        w1_dist = float(np.mean(np.abs(cdf_ref - cdf_syn)))
        return w1_dist


class SymplecticAudioVariationIntegrator:
    """
    相空间保辛映射变奏生成器 (Symplectic Phase-Space Mapping)：
    """

    @staticmethod
    def step_symplectic_map(
        pitch_coord: float,
        damping_momentum: float,
        step_size: float = 0.05,
    ) -> Tuple[float, float]:
        new_p = damping_momentum - step_size * pitch_coord
        new_q = pitch_coord + step_size * new_p
        return new_q, new_p


try:
    from scipy import signal as sp_signal
    HAS_SCIPY = True
except ImportError:
    sp_signal = None
    HAS_SCIPY = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False

logger = logging.getLogger("SoundForge")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] [SoundForge:%(levelname)s] %(message)s")
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ============================================================================
# 1. 枚举与核心声学常量 (Enums & Acoustic Constants)
# ============================================================================

SPEED_OF_SOUND = 343.0  # m/s (20°C 干燥空气声速)


class ActionType(str, Enum):
    WALK = "walk"
    RUN = "run"
    SPRINT = "sprint"
    JUMP = "jump"
    LAND = "land"
    CROUCH = "crouch"
    ROLL = "roll"
    DODGE = "dodge"
    DRAW_WEAPON = "draw_weapon"
    SHEATHE_WEAPON = "sheathe_weapon"
    SWING = "swing"
    SLASH = "slash"
    HEAVY_CHOP = "heavy_chop"
    THRUST = "thrust"
    PARRY = "parry"
    WEAPON_CLASH = "weapon_clash"
    WEAPON_SPIN = "weapon_spin"
    WEAPON_DROP = "weapon_drop"
    BOW_DRAW = "bow_draw"
    ARROW_RELEASE = "arrow_release"
    THROW_OBJECT = "throw_object"
    OBJECT_FALL = "object_fall"
    BODY_IMPACT = "body_impact"
    PUNCH = "punch"
    KICK = "kick"
    EXPLOSION = "explosion"
    SHOCKWAVE = "shockwave"
    ENERGY_CHARGE = "energy_charge"
    ENERGY_RELEASE = "energy_release"
    ENERGY_BEAM = "energy_beam"
    SPATIAL_SLASH = "spatial_slash"


class ActionPhase(str, Enum):
    PREPARATION = "Preparation"       # 1. 准备
    ANTICIPATION = "Anticipation"     # 2. 蓄力
    ACCELERATION = "Acceleration"     # 3. 加速
    MOTION = "Motion"                 # 4. 运动
    CONTACT = "Contact"               # 5. 接触
    IMPACT = "Impact"                 # 6. 冲击
    REACTION = "Reaction"             # 7. 反应
    RECOVERY = "Recovery"             # 8. 恢复


class MaterialType(str, Enum):
    IRON = "iron"
    STEEL = "steel"
    COPPER = "copper"
    ALUMINUM = "aluminum"
    WOOD = "wood"
    STONE = "stone"
    GLASS = "glass"
    CERAMIC = "ceramic"
    LEATHER = "leather"
    CLOTH = "cloth"
    SKIN = "skin"
    WATER = "water"
    FIRE = "fire"
    ICE = "ice"
    MAGIC_ENERGY = "magic_energy"
    SCIFI_MECH = "scifi_mech"


class WeaponType(str, Enum):
    LONGSWORD = "longsword"
    GREATSWORD = "greatsword"
    SHORTSWORD = "shortsword"
    DAGGER = "dagger"
    SPEAR = "spear"
    POLEARM = "polearm"
    BATTLEAXE = "battleaxe"
    WARHAMMER = "warhammer"
    BOW = "bow"
    MAGIC_WEAPON = "magic_weapon"
    SCIFI_WEAPON = "scifi_weapon"


class GroundMaterial(str, Enum):
    STONE_SLAB = "stone_slab"
    WOOD_FLOOR = "wood_floor"
    GRASS = "grass"
    SAND = "sand"
    SNOW = "snow"
    WATER = "water"
    METAL_FLOOR = "metal_floor"
    MUD = "mud"
    TILE = "tile"
    GRAVEL = "gravel"


class EnvironmentType(str, Enum):
    SMALL_ROOM = "small_room"
    LARGE_HALL = "large_hall"
    CASTLE = "castle"
    UNDERGROUND_CAVE = "underground_cave"
    FOREST = "forest"
    VALLEY = "valley"
    CITY_STREET = "city_street"
    OPEN_BATTLEFIELD = "open_battlefield"
    TUNNEL = "tunnel"
    METAL_SPACE = "metal_space"


class TrackType(str, Enum):
    DIALOGUE = "Dialogue Track"
    FOOTSTEP = "Footstep Track"
    WEAPON = "Weapon Track"
    CLOTH = "Cloth Track"
    IMPACT = "Impact Track"
    EXPLOSION = "Explosion Track"
    MAGIC = "Magic Track"
    ENVIRONMENT = "Environment Track"
    AMBIENCE = "Ambience Track"
    MUSIC = "Music Track"
    CINEMATIC_FX = "Cinematic FX Track"


class CinematicPreset(str, Enum):
    REALISTIC_CINEMA = "Realistic Cinema"
    HOLLYWOOD_ACTION = "Hollywood Action"
    DARK_FANTASY = "Dark Fantasy"
    EPIC_FANTASY = "Epic Fantasy"
    MARTIAL_ARTS = "Martial Arts"
    ANIME_CINEMATIC = "Anime Cinematic"
    SCIFI_COMBAT = "Sci-Fi Combat"
    HORROR_ATMOSPHERE = "Horror Atmosphere"
    HISTORICAL_WARFARE = "Historical Warfare"
    AAA_GAME_COMBAT = "AAA Game Combat"
    HYPER_REALISTIC = "Hyper Realistic"
    STYLIZED_IMPACT = "Stylized Impact"


class LoudnessStandard(str, Enum):
    YOUTUBE = "YouTube"         # -14.0 LUFS, -1.0 dBTP
    STREAMING = "Streaming"     # -14.0 LUFS, -1.0 dBTP
    FILM = "Film"               # -24.0 LUFS, -2.0 dBTP
    GAME = "Game"               # -18.0 LUFS, -1.0 dBTP
    BROADCAST = "Broadcast"     # -23.0 LUFS, -1.0 dBTP


# ============================================================================
# 2. 统一数据结构 (Section 15 Unified Data Structures)
# ============================================================================

@dataclass
class SpatialPosition:
    """三维空间坐标（相对于摄像机：x左-右+，y下-上+，z前+后-，单位：米）"""
    x: float = 0.0
    y: float = 0.0
    z: float = 2.5

    @property
    def distance(self) -> float:
        return max(0.15, math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2))

    @property
    def azimuth_deg(self) -> float:
        return math.degrees(math.atan2(self.x, max(0.01, abs(self.z))))

    @property
    def elevation_deg(self) -> float:
        horiz = math.sqrt(self.x ** 2 + self.z ** 2)
        return math.degrees(math.atan2(self.y, max(0.01, horiz)))

    def to_dict(self) -> Dict[str, float]:
        return {
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "z": round(self.z, 3),
            "distance": round(self.distance, 3),
            "azimuth_deg": round(self.azimuth_deg, 1),
            "elevation_deg": round(self.elevation_deg, 1),
        }


@dataclass
class ActionEvent:
    """Section 15 标准动作事件数据结构"""
    action_id: str
    actor_id: str
    action_type: str
    start_frame: int
    end_frame: int
    action_phase: str = ActionPhase.IMPACT.value
    velocity: float = 5.0               # m/s
    acceleration: float = 12.0          # m/s^2
    trajectory: List[Dict[str, float]] = field(default_factory=list)
    contact_target: Optional[str] = None
    contact_timestamp: float = 0.0      # 秒 (高精度亚帧时间戳)
    confidence: float = 0.95
    weapon_type: Optional[str] = None
    primary_material: str = MaterialType.STEEL.value
    secondary_material: str = MaterialType.STEEL.value
    ground_material: str = GroundMaterial.STONE_SLAB.value
    actor_mass_kg: float = 75.0
    spatial_position: Dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.0, "z": 2.5})
    occluded: bool = False
    occlusion_factor: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class SoundEvent:
    """Section 15 标准声音事件数据结构"""
    event_id: str
    event_type: str
    source_object_id: str
    action_id: str
    start_time: float
    end_time: float
    sync_timestamp: float
    duration: float
    intensity: float                    # 0.0 ~ 1.0+
    material: str
    velocity: float                     # m/s
    direction: str                      # e.g., "left_to_right", "right_to_left", "center"
    spatial_position: Dict[str, float]
    distance: float                     # meters
    sound_layers: List[Dict[str, Any]] = field(default_factory=list)
    generation_status: str = "pending"  # pending, generated, synced, mixed, repaired, failed
    audio_asset_id: Optional[str] = None
    confidence: float = 0.95
    track_name: str = TrackType.IMPACT.value
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class AudioAsset:
    """Section 15 标准音频资产数据结构"""
    asset_id: str
    file_path: str
    sample_rate: int = 48000
    bit_depth: int = 24
    channels: int = 2
    duration: float = 0.0
    loudness: float = -18.0             # Integrated LUFS
    peak: float = -1.0                  # dBFS
    source_model: str = "SoundForge-PhysicalDSP-v2.0"
    generation_prompt: str = ""
    license_metadata: str = "Royalty-Free / Physical Procedural Synthesis (100% Cleared)"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class SceneDescription:
    """Section 3.1 结构化场景分析结果"""
    scene_id: str
    environment_type: str = EnvironmentType.CASTLE.value
    is_indoor: bool = True
    weather: str = "clear"
    scene_scale: str = "large"          # small, medium, large, massive
    ground_material: str = GroundMaterial.STONE_SLAB.value
    wall_material: str = MaterialType.STONE.value
    major_objects: List[str] = field(default_factory=list)
    camera_perspective: str = "third_person_dynamic"
    shot_scale: str = "medium"          # close_up, medium, wide
    camera_distance_m: float = 3.0
    cut_timestamps: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# ============================================================================
# 3. 材质物理声学数据库与电影预设参数 (Material Physics & Cinematic Presets)
# ============================================================================

MATERIAL_ACOUSTIC_DB: Dict[str, Dict[str, Any]] = {
    MaterialType.STEEL.value: {
        "modes_hz": [1180.0, 2460.0, 3890.0, 5620.0, 7850.0, 10400.0],
        "mode_gains": [1.0, 0.85, 0.72, 0.55, 0.40, 0.25],
        "decay_s": 0.68,
        "hardness": 0.95,
        "brightness": 0.92,
        "dispersion_strength": 0.14,  # 欧拉-伯努利梁色散强度
        "beating_hz": 6.5,            # 简并模态双峰拍频 (剑鸣颤动频率)
        "debris_freq_range": (2500.0, 9500.0),
    },
    MaterialType.IRON.value: {
        "modes_hz": [820.0, 1740.0, 2910.0, 4350.0, 6100.0],
        "mode_gains": [1.0, 0.90, 0.65, 0.42, 0.22],
        "decay_s": 0.44,
        "hardness": 0.88,
        "brightness": 0.72,
        "dispersion_strength": 0.11,
        "beating_hz": 4.8,
        "debris_freq_range": (1800.0, 7200.0),
    },
    MaterialType.COPPER.value: {
        "modes_hz": [740.0, 1580.0, 2640.0, 3980.0, 5400.0],
        "mode_gains": [1.0, 0.80, 0.58, 0.35, 0.18],
        "decay_s": 0.52,
        "hardness": 0.76,
        "brightness": 0.68,
        "dispersion_strength": 0.09,
        "beating_hz": 5.2,
        "debris_freq_range": (1600.0, 6500.0),
    },
    MaterialType.ALUMINUM.value: {
        "modes_hz": [1350.0, 2820.0, 4410.0, 6300.0],
        "mode_gains": [1.0, 0.75, 0.48, 0.25],
        "decay_s": 0.34,
        "hardness": 0.78,
        "brightness": 0.84,
        "dispersion_strength": 0.10,
        "beating_hz": 7.0,
        "debris_freq_range": (2200.0, 8200.0),
    },
    MaterialType.WOOD.value: {
        "modes_hz": [240.0, 485.0, 820.0, 1340.0],
        "mode_gains": [1.0, 0.70, 0.38, 0.15],
        "decay_s": 0.11,
        "hardness": 0.52,
        "brightness": 0.38,
        "dispersion_strength": 0.03,
        "beating_hz": 2.0,
        "debris_freq_range": (600.0, 3400.0),
    },
    MaterialType.STONE.value: {
        "modes_hz": [165.0, 390.0, 920.0, 2150.0],
        "mode_gains": [1.0, 0.82, 0.50, 0.28],
        "decay_s": 0.09,
        "hardness": 0.92,
        "brightness": 0.55,
        "dispersion_strength": 0.04,
        "beating_hz": 1.5,
        "debris_freq_range": (900.0, 5200.0),
    },
    MaterialType.GLASS.value: {
        "modes_hz": [2100.0, 4350.0, 6800.0, 9600.0, 12800.0],
        "mode_gains": [0.9, 1.0, 0.85, 0.65, 0.45],
        "decay_s": 0.38,
        "hardness": 0.98,
        "brightness": 0.98,
        "dispersion_strength": 0.16,
        "beating_hz": 9.5,
        "debris_freq_range": (3800.0, 13500.0),
    },
    MaterialType.CERAMIC.value: {
        "modes_hz": [1680.0, 3520.0, 5800.0, 8400.0],
        "mode_gains": [1.0, 0.88, 0.60, 0.32],
        "decay_s": 0.22,
        "hardness": 0.94,
        "brightness": 0.86,
        "dispersion_strength": 0.12,
        "beating_hz": 8.0,
        "debris_freq_range": (2800.0, 9800.0),
    },
    MaterialType.LEATHER.value: {
        "modes_hz": [140.0, 310.0, 680.0],
        "mode_gains": [1.0, 0.65, 0.30],
        "decay_s": 0.06,
        "hardness": 0.35,
        "brightness": 0.28,
        "dispersion_strength": 0.01,
        "beating_hz": 0.0,
        "debris_freq_range": (400.0, 2200.0),
    },
    MaterialType.CLOTH.value: {
        "modes_hz": [220.0, 540.0, 1200.0],
        "mode_gains": [0.7, 0.8, 0.5],
        "decay_s": 0.04,
        "hardness": 0.15,
        "brightness": 0.32,
        "dispersion_strength": 0.0,
        "beating_hz": 0.0,
        "debris_freq_range": (800.0, 4500.0),
    },
    MaterialType.SKIN.value: {
        "modes_hz": [110.0, 240.0, 620.0],
        "mode_gains": [1.0, 0.75, 0.35],
        "decay_s": 0.05,
        "hardness": 0.30,
        "brightness": 0.25,
        "dispersion_strength": 0.02,
        "beating_hz": 0.0,
        "debris_freq_range": (300.0, 1800.0),
    },
    MaterialType.WATER.value: {
        "modes_hz": [450.0, 920.0, 1850.0, 3200.0],
        "mode_gains": [0.8, 1.0, 0.7, 0.4],
        "decay_s": 0.18,
        "hardness": 0.25,
        "brightness": 0.65,
        "dispersion_strength": 0.20,
        "beating_hz": 4.0,
        "debris_freq_range": (700.0, 6800.0),
    },
    MaterialType.FIRE.value: {
        "modes_hz": [180.0, 420.0, 1100.0, 2800.0],
        "mode_gains": [1.0, 0.8, 0.5, 0.3],
        "decay_s": 0.35,
        "hardness": 0.20,
        "brightness": 0.60,
        "dispersion_strength": 0.05,
        "beating_hz": 3.0,
        "debris_freq_range": (1200.0, 8500.0),
    },
    MaterialType.ICE.value: {
        "modes_hz": [1850.0, 3900.0, 6400.0, 9200.0],
        "mode_gains": [1.0, 0.85, 0.68, 0.42],
        "decay_s": 0.30,
        "hardness": 0.91,
        "brightness": 0.90,
        "dispersion_strength": 0.15,
        "beating_hz": 8.5,
        "debris_freq_range": (3000.0, 11000.0),
    },
    MaterialType.MAGIC_ENERGY.value: {
        "modes_hz": [440.0, 880.0, 1760.0, 3520.0, 7040.0],
        "mode_gains": [0.9, 1.0, 0.85, 0.70, 0.50],
        "decay_s": 0.85,
        "hardness": 0.85,
        "brightness": 0.95,
        "dispersion_strength": 0.22,
        "beating_hz": 7.5,
        "debris_freq_range": (1500.0, 12000.0),
    },
    MaterialType.SCIFI_MECH.value: {
        "modes_hz": [620.0, 1480.0, 3120.0, 6400.0, 9800.0],
        "mode_gains": [1.0, 0.92, 0.80, 0.65, 0.45],
        "decay_s": 0.55,
        "hardness": 0.96,
        "brightness": 0.90,
        "dispersion_strength": 0.18,
        "beating_hz": 6.0,
        "debris_freq_range": (2000.0, 11000.0),
    },
}

WEAPON_PHYSICS_DB: Dict[str, Dict[str, float]] = {
    WeaponType.LONGSWORD.value: {"length_m": 1.15, "mass_kg": 1.4, "blade_width_m": 0.045, "whoosh_center_hz": 680.0, "ring_factor": 1.0},
    WeaponType.GREATSWORD.value: {"length_m": 1.65, "mass_kg": 3.2, "blade_width_m": 0.065, "whoosh_center_hz": 360.0, "ring_factor": 1.35},
    WeaponType.SHORTSWORD.value: {"length_m": 0.68, "mass_kg": 0.85, "blade_width_m": 0.038, "whoosh_center_hz": 960.0, "ring_factor": 0.85},
    WeaponType.DAGGER.value: {"length_m": 0.32, "mass_kg": 0.40, "blade_width_m": 0.025, "whoosh_center_hz": 1450.0, "ring_factor": 0.65},
    WeaponType.SPEAR.value: {"length_m": 2.10, "mass_kg": 1.9, "blade_width_m": 0.035, "whoosh_center_hz": 780.0, "ring_factor": 0.75},
    WeaponType.POLEARM.value: {"length_m": 2.30, "mass_kg": 2.8, "blade_width_m": 0.055, "whoosh_center_hz": 450.0, "ring_factor": 1.10},
    WeaponType.BATTLEAXE.value: {"length_m": 1.10, "mass_kg": 2.6, "blade_width_m": 0.140, "whoosh_center_hz": 410.0, "ring_factor": 0.90},
    WeaponType.WARHAMMER.value: {"length_m": 1.20, "mass_kg": 4.2, "blade_width_m": 0.120, "whoosh_center_hz": 270.0, "ring_factor": 0.70},
    WeaponType.BOW.value: {"length_m": 1.50, "mass_kg": 0.9, "blade_width_m": 0.020, "whoosh_center_hz": 1200.0, "ring_factor": 0.50},
    WeaponType.MAGIC_WEAPON.value: {"length_m": 1.25, "mass_kg": 1.2, "blade_width_m": 0.045, "whoosh_center_hz": 880.0, "ring_factor": 1.50},
    WeaponType.SCIFI_WEAPON.value: {"length_m": 1.10, "mass_kg": 1.5, "blade_width_m": 0.040, "whoosh_center_hz": 1050.0, "ring_factor": 1.25},
}

ENVIRONMENT_REVERB_DB: Dict[str, Dict[str, float]] = {
    EnvironmentType.SMALL_ROOM.value: {
        "rt60_s": 0.32, "pre_delay_ms": 6.0, "diffusion": 0.72, "damping": 0.55, "base_wet": 0.14, "early_gain": 0.25
    },
    EnvironmentType.LARGE_HALL.value: {
        "rt60_s": 1.85, "pre_delay_ms": 28.0, "diffusion": 0.85, "damping": 0.35, "base_wet": 0.32, "early_gain": 0.22
    },
    EnvironmentType.CASTLE.value: {
        "rt60_s": 2.40, "pre_delay_ms": 35.0, "diffusion": 0.80, "damping": 0.28, "base_wet": 0.36, "early_gain": 0.28
    },
    EnvironmentType.UNDERGROUND_CAVE.value: {
        "rt60_s": 3.10, "pre_delay_ms": 42.0, "diffusion": 0.88, "damping": 0.22, "base_wet": 0.44, "early_gain": 0.32
    },
    EnvironmentType.FOREST.value: {
        "rt60_s": 0.75, "pre_delay_ms": 18.0, "diffusion": 0.92, "damping": 0.68, "base_wet": 0.18, "early_gain": 0.16
    },
    EnvironmentType.VALLEY.value: {
        "rt60_s": 2.80, "pre_delay_ms": 85.0, "diffusion": 0.65, "damping": 0.45, "base_wet": 0.28, "early_gain": 0.18
    },
    EnvironmentType.CITY_STREET.value: {
        "rt60_s": 1.15, "pre_delay_ms": 22.0, "diffusion": 0.68, "damping": 0.42, "base_wet": 0.22, "early_gain": 0.26
    },
    EnvironmentType.OPEN_BATTLEFIELD.value: {
        "rt60_s": 0.60, "pre_delay_ms": 30.0, "diffusion": 0.60, "damping": 0.72, "base_wet": 0.12, "early_gain": 0.10
    },
    EnvironmentType.TUNNEL.value: {
        "rt60_s": 2.20, "pre_delay_ms": 14.0, "diffusion": 0.58, "damping": 0.25, "base_wet": 0.40, "early_gain": 0.38
    },
    EnvironmentType.METAL_SPACE.value: {
        "rt60_s": 1.65, "pre_delay_ms": 9.0, "diffusion": 0.75, "damping": 0.15, "base_wet": 0.35, "early_gain": 0.34
    },
}

CINEMATIC_PRESET_PROFILES: Dict[str, Dict[str, float]] = {
    CinematicPreset.REALISTIC_CINEMA.value: {"sub_boost": 1.0, "transient_sharpness": 1.0, "reverb_scale": 1.0, "cinematic_layer_gain": 0.35, "pre_suction": 0.12},
    CinematicPreset.HOLLYWOOD_ACTION.value: {"sub_boost": 1.45, "transient_sharpness": 1.25, "reverb_scale": 1.15, "cinematic_layer_gain": 0.85, "pre_suction": 0.35},
    CinematicPreset.DARK_FANTASY.value: {"sub_boost": 1.35, "transient_sharpness": 1.10, "reverb_scale": 1.40, "cinematic_layer_gain": 0.78, "pre_suction": 0.30},
    CinematicPreset.EPIC_FANTASY.value: {"sub_boost": 1.40, "transient_sharpness": 1.15, "reverb_scale": 1.50, "cinematic_layer_gain": 0.82, "pre_suction": 0.32},
    CinematicPreset.MARTIAL_ARTS.value: {"sub_boost": 1.20, "transient_sharpness": 1.45, "reverb_scale": 0.90, "cinematic_layer_gain": 0.72, "pre_suction": 0.28},
    CinematicPreset.ANIME_CINEMATIC.value: {"sub_boost": 1.55, "transient_sharpness": 1.50, "reverb_scale": 1.20, "cinematic_layer_gain": 0.95, "pre_suction": 0.45},
    CinematicPreset.SCIFI_COMBAT.value: {"sub_boost": 1.40, "transient_sharpness": 1.35, "reverb_scale": 1.10, "cinematic_layer_gain": 0.88, "pre_suction": 0.38},
    CinematicPreset.HORROR_ATMOSPHERE.value: {"sub_boost": 1.30, "transient_sharpness": 1.20, "reverb_scale": 1.65, "cinematic_layer_gain": 0.75, "pre_suction": 0.42},
    CinematicPreset.HISTORICAL_WARFARE.value: {"sub_boost": 1.15, "transient_sharpness": 1.15, "reverb_scale": 1.05, "cinematic_layer_gain": 0.55, "pre_suction": 0.15},
    CinematicPreset.AAA_GAME_COMBAT.value: {"sub_boost": 1.50, "transient_sharpness": 1.40, "reverb_scale": 1.15, "cinematic_layer_gain": 0.90, "pre_suction": 0.38},
    CinematicPreset.HYPER_REALISTIC.value: {"sub_boost": 0.95, "transient_sharpness": 1.15, "reverb_scale": 0.95, "cinematic_layer_gain": 0.20, "pre_suction": 0.05},
    CinematicPreset.STYLIZED_IMPACT.value: {"sub_boost": 1.65, "transient_sharpness": 1.45, "reverb_scale": 1.25, "cinematic_layer_gain": 1.00, "pre_suction": 0.48},
}

LOUDNESS_TARGETS_DB: Dict[str, Dict[str, float]] = {
    LoudnessStandard.YOUTUBE.value: {"target_lufs": -14.0, "true_peak_dbtp": -1.0},
    LoudnessStandard.STREAMING.value: {"target_lufs": -14.0, "true_peak_dbtp": -1.0},
    LoudnessStandard.FILM.value: {"target_lufs": -24.0, "true_peak_dbtp": -2.0},
    LoudnessStandard.GAME.value: {"target_lufs": -18.0, "true_peak_dbtp": -1.0},
    LoudnessStandard.BROADCAST.value: {"target_lufs": -23.0, "true_peak_dbtp": -1.0},
}


# ============================================================================
# 4. 底层物理 DSP 算子与非线性声学原语 (v2 Upgraded DSPPrimitives)
# ============================================================================

class DSPPrimitives:
    """提供分形噪声 (/f$ Pink / /f^2$ Brown)、连续重叠相加时变滤波、色散双峰模态谐振器、赫兹接触脉冲与粘滑摩擦算子"""

    @staticmethod
    def burgers_shock_steepening(
        signal: np.ndarray,
        sample_rate: int,
        peak_overpressure_kpa: float = 45.0,
        propagation_distance_m: float = 8.0,
    ) -> np.ndarray:
        if HAS_MATH_PHYSICS:
            return BurgersNonlinearShockEngine.apply_burgers_shock_steepening(
                signal=signal,
                sample_rate=sample_rate,
                peak_overpressure_kpa=peak_overpressure_kpa,
                propagation_distance_m=propagation_distance_m,
            )
        return signal

    @staticmethod
    def pink_noise(num_samples: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """频域 $1/\\sqrt{f}$ 精确塑形粉红噪声（每倍频程能量相等，贴合自然空气湍流与布料摩擦）"""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if rng is None:
            rng = np.random.default_rng(42)
        white = rng.standard_normal(num_samples).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(num_samples)
        scale = np.ones_like(freqs, dtype=np.float32)
        scale[1:] = 1.0 / np.sqrt(np.maximum(freqs[1:], 1.0 / max(2, num_samples)))
        scale[0] = 0.0
        pink = np.fft.irfft(spec * scale, n=num_samples).astype(np.float32)
        std = float(np.std(pink))
        return (pink / max(1e-6, std)).astype(np.float32)

    @staticmethod
    def brown_noise(num_samples: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """$1/f^2$ 布朗噪声（富含深沉轰鸣与大地低频震动感）"""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        if rng is None:
            rng = np.random.default_rng(42)
        white = rng.standard_normal(num_samples).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(num_samples)
        scale = np.zeros_like(freqs, dtype=np.float32)
        scale[1:] = 1.0 / np.maximum(freqs[1:], 2.0 / max(4, num_samples))
        brown = np.fft.irfft(spec * scale, n=num_samples).astype(np.float32)
        std = float(np.std(brown))
        return (brown / max(1e-6, std)).astype(np.float32)

    @staticmethod
    def biquad_filter(
        signal: np.ndarray,
        cutoff_hz: Union[float, Tuple[float, float]],
        sample_rate: int,
        btype: str = "low",
        order: int = 2,
    ) -> np.ndarray:
        if len(signal) < 16:
            return signal.astype(np.float32)
        nyq = 0.5 * sample_rate
        if isinstance(cutoff_hz, (tuple, list)):
            low = max(15.0, min(float(cutoff_hz[0]), nyq * 0.95)) / nyq
            high = max(low + 0.005, min(float(cutoff_hz[1]), nyq * 0.98)) / nyq
            wn: Union[float, List[float]] = [low, high]
        else:
            wn = max(15.0, min(float(cutoff_hz), nyq * 0.98)) / nyq

        if HAS_SCIPY:
            b, a = sp_signal.butter(order, wn, btype=btype)
            return sp_signal.lfilter(b, a, signal).astype(np.float32)

        # 纯 NumPy 频域理想过渡带滤波回退
        spec = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)
        if isinstance(cutoff_hz, (tuple, list)):
            f_lo, f_hi = float(cutoff_hz[0]), float(cutoff_hz[1])
            mask = np.exp(-((np.maximum(0.0, f_lo - freqs) / max(20.0, 0.25 * f_lo)) ** 2)) * np.exp(
                -((np.maximum(0.0, freqs - f_hi) / max(50.0, 0.2 * f_hi)) ** 2)
            )
        elif btype == "low":
            fc = float(cutoff_hz)
            mask = 1.0 / np.sqrt(1.0 + (freqs / max(20.0, fc)) ** (2 * order))
        else:
            fc = float(cutoff_hz)
            mask = 1.0 / np.sqrt(1.0 + (max(20.0, fc) / np.maximum(1.0, freqs)) ** (2 * order))
        return np.fft.irfft(spec * mask, n=len(signal)).astype(np.float32)

    @staticmethod
    def high_shelf_filter(
        signal: np.ndarray,
        shelf_freq_hz: float,
        gain_db: float,
        sample_rate: int,
    ) -> np.ndarray:
        """二阶双线性高架滤波器（用于 ITU-R BS.1770 K-Weighting 头模衍射滤波与双耳高频阴影）"""
        if len(signal) < 8 or abs(gain_db) < 0.05:
            return signal.astype(np.float32)
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * math.pi * max(40.0, min(shelf_freq_hz, sample_rate * 0.45)) / sample_rate
        cos_w0 = math.cos(w0)
        sin_w0 = math.sin(w0)
        alpha = sin_w0 / 2.0 * math.sqrt((A + 1.0 / A) * (1.0 / 0.7071 - 1.0) + 2.0)
        two_sqrtA_alpha = 2.0 * math.sqrt(A) * alpha

        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrtA_alpha)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrtA_alpha)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrtA_alpha
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrtA_alpha

        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        if HAS_SCIPY:
            return sp_signal.lfilter(b, a, signal).astype(np.float32)
        spec = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)
        gain_curve = 1.0 + (10.0 ** (gain_db / 20.0) - 1.0) / (1.0 + (shelf_freq_hz / np.maximum(1.0, freqs)) ** 2)
        return np.fft.irfft(spec * gain_curve, n=len(signal)).astype(np.float32)

    @staticmethod
    def hertzian_contact_pulse(
        num_samples: int,
        sample_rate: int,
        contact_duration_s: float = 0.0025,
        hardness: float = 0.90,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        赫兹非线性弹性接触力学脉冲 (Hertzian Contact Law $F(t) \\propto \\sin(\\pi t / \\tau_c)^{3/2}$)：
        硬度越高，接触时长 $\\tau_c$ 越短（钢对钢 ~0.8ms，木对木 ~3.5ms），激发更宽的高频瞬态能量。
        """
        if rng is None:
            rng = np.random.default_rng(77)
        out = np.zeros(num_samples, dtype=np.float32)
        tau = max(0.0005, contact_duration_s * (1.85 - 1.25 * hardness))
        n_pulse = max(6, min(num_samples, int(tau * sample_rate)))
        t_norm = np.linspace(0.0, 1.0, n_pulse, dtype=np.float32)
        half_sine = np.maximum(0.0, np.sin(math.pi * t_norm)) ** 1.5

        # 叠加表面微观粗糙度断裂脉冲簇 (Micro-asperity fracture bursts)
        roughness = 1.0 + 0.65 * hardness * rng.standard_normal(n_pulse).astype(np.float32)
        out[:n_pulse] = half_sine * roughness
        return out

    @staticmethod
    def stick_slip_friction(
        num_samples: int,
        sample_rate: int,
        slip_rate_hz: float = 180.0,
        irregularity: float = 0.35,
        resonance_band: Tuple[float, float] = (900.0, 5200.0),
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        物理粘滑摩擦合成 (Stick-Slip Friction)：
        模拟拔剑刀身刮擦鞘口、木弓弯曲吱呀声、皮甲紧绷时的微观“粘附蓄能—突然滑动释放”锯齿脉冲序列。
        """
        if rng is None:
            rng = np.random.default_rng(88)
        sig = np.zeros(num_samples, dtype=np.float32)
        mean_step = max(8.0, sample_rate / max(15.0, slip_rate_hz))
        pos = 0.0
        while int(pos) < num_samples - 8:
            idx = int(pos)
            grain_len = max(6, min(num_samples - idx, int(mean_step * 0.65)))
            t_g = np.linspace(0.0, 1.0, grain_len, dtype=np.float32)
            # 快速跃升、指数释放的非对称微脉冲
            pulse = (1.0 - t_g) ** 2.4 * rng.uniform(0.45, 1.0)
            sig[idx:idx + grain_len] += pulse
            step = mean_step * (1.0 + rng.uniform(-irregularity, irregularity))
            pos += max(4.0, step)

        pink = DSPPrimitives.pink_noise(num_samples, rng=rng)
        combined = 0.70 * sig + 0.30 * sig * pink
        return DSPPrimitives.biquad_filter(combined, resonance_band, sample_rate, btype="band")

    @staticmethod
    def modal_resonator_bank(
        num_samples: int,
        sample_rate: int,
        modes_hz: List[float],
        mode_gains: List[float],
        decay_s: float,
        inharmonicity: float = 0.015,
        pitch_scale: float = 1.0,
        dispersion_strength: float = 0.12,
        beating_hz: float = 5.5,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        v2 升级版物理模态谐振器组：
        1. 欧拉-伯努利梁弯曲波色散啾声 (Dispersion Chirp：击打瞬间高频波速快，前 25ms 频率快速微降，产生真实金属“铮/叮”瞬态咬合感)
        2. 简并模态分裂拍频 (Twin-Mode Beating：真实剑身截面微非对称导致同一模态分裂为 $f_n \\pm \\Delta f/2$，产生剑鸣余音的自然起伏)
        3. 频率相关内摩擦阻尼 (高频模态衰减快于基频模态)
        """
        if rng is None:
            rng = np.random.default_rng(42)
        t = np.arange(num_samples, dtype=np.float32) / sample_rate
        out = np.zeros(num_samples, dtype=np.float32)

        # 接触初期 22ms 非线性张力/色散频率滑落曲线
        chirp_env = 1.0 + dispersion_strength * np.exp(-t / 0.018).astype(np.float32)

        for idx, (f0, g0) in enumerate(zip(modes_hz, mode_gains)):
            detune = 1.0 + inharmonicity * ((idx + 1) ** 1.32) * rng.uniform(-0.25, 0.65)
            base_freq = f0 * pitch_scale * detune
            if base_freq >= 0.46 * sample_rate:
                continue

            mode_decay = max(0.012, decay_s / (1.0 + 0.48 * idx))
            env = np.exp(-t / mode_decay).astype(np.float32)

            # 瞬时频率积分得到连续相位
            inst_freq = base_freq * (chirp_env if idx >= 1 else (1.0 + 0.35 * dispersion_strength * np.exp(-t / 0.015)))
            phase1 = np.cumsum(2.0 * math.pi * inst_freq / sample_rate) + rng.uniform(0.0, 2.0 * math.pi)
            wave1 = np.sin(phase1).astype(np.float32)

            if beating_hz > 0.5 and idx < 4:
                # 双生分裂模态形成真实金属余音拍频
                beat_df = beating_hz * (1.0 + 0.3 * idx) * rng.uniform(0.8, 1.25)
                phase2 = phase1 + 2.0 * math.pi * beat_df * t + rng.uniform(0.0, math.pi)
                wave_pair = 0.62 * wave1 + 0.38 * np.sin(phase2).astype(np.float32)
            else:
                wave_pair = wave1

            out += g0 * env * wave_pair
        return out

    @staticmethod
    def dynamic_formant_whoosh(
        num_samples: int,
        sample_rate: int,
        start_freq_hz: float,
        peak_freq_hz: float,
        end_freq_hz: float,
        peak_ratio: float = 0.58,
        q_factor: float = 3.5,
        blade_width_m: float = 0.045,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        v2 升级版连续重叠相加 (50% Overlap-Add Hann Window) 空气动力学破风声合成：
        - 基底采用 $1/f$ 粉红湍流噪声（而非刺耳白噪声）
        - 采用 50% 重叠余弦窗平滑过渡时变带通滤波，彻底消除分块边界相位跳变与咔哒伪影
        - 结合卡门涡街脱落频率 (Strouhal Vortex Shedding $f = \\text{St} \\cdot v / d$) 双谐波空气切割啸叫
        """
        if rng is None:
            rng = np.random.default_rng(101)
        if num_samples < 64:
            return np.zeros(num_samples, dtype=np.float32)

        turbulence = DSPPrimitives.pink_noise(num_samples, rng=rng)

        peak_idx = max(8, min(num_samples - 8, int(num_samples * peak_ratio)))
        f_up = np.linspace(start_freq_hz, peak_freq_hz, peak_idx, dtype=np.float32)
        f_dn = np.linspace(peak_freq_hz, end_freq_hz, num_samples - peak_idx, dtype=np.float32)
        freq_curve = np.concatenate([f_up, f_dn])

        env_up = np.maximum(0.0, np.sin(np.linspace(0.0, 0.5 * math.pi, peak_idx, dtype=np.float32))) ** 1.8
        env_dn = np.maximum(0.0, np.cos(np.linspace(0.0, 0.5 * math.pi, num_samples - peak_idx, dtype=np.float32))) ** 2.2
        amp_env = np.concatenate([env_up, env_dn])

        # 50% Overlap-Add 平滑时变共振峰滤波
        win_size = min(512, max(64, (num_samples // 8) * 2))
        hop = max(32, win_size // 2)
        hann = np.hanning(win_size).astype(np.float32)
        out = np.zeros(num_samples + win_size, dtype=np.float32)
        norm_win = np.zeros(num_samples + win_size, dtype=np.float32)
        padded_turb = np.pad(turbulence, (0, win_size))

        for start in range(0, num_samples, hop):
            mid = min(num_samples - 1, start + hop)
            fc = float(freq_curve[mid])
            bw = max(70.0, fc / max(1.1, q_factor))
            chunk = padded_turb[start:start + win_size]
            filtered = DSPPrimitives.biquad_filter(
                chunk,
                (max(35.0, fc - 0.5 * bw), min(sample_rate * 0.46, fc + 0.75 * bw)),
                sample_rate,
                btype="band",
            )
            out[start:start + win_size] += filtered * hann
            norm_win[start:start + win_size] += hann

        out_clean = out[:num_samples] / np.maximum(1e-4, norm_win[:num_samples])

        # 卡门涡街脱落刃口啸叫 (Strouhal Edge Tone)
        edge_sharpness = float(np.clip(0.045 / max(0.015, blade_width_m), 0.5, 1.8))
        phase = np.cumsum(2.0 * math.pi * (freq_curve * 1.15) / sample_rate)
        whistle = (0.26 * np.sin(phase) + 0.11 * np.sin(2.02 * phase)).astype(np.float32) * edge_sharpness
        combined = (0.80 * out_clean + whistle * out_clean * 1.35) * amp_env
        return combined.astype(np.float32)


# ============================================================================
# 5. 视觉理解、AI 声音导演与多阶段微时序编排 (Sections 3, 8, 10)
# ============================================================================

class SceneAnalyzer:
    """3.1 场景分析：识别室内外、规模、地面材质、墙壁结构与镜头远近"""

    def analyze_video_scene(
        self,
        video_path: Optional[str] = None,
        scene_hint: Optional[Dict[str, Any]] = None,
    ) -> SceneDescription:
        hint = scene_hint or {}
        scene_id = hint.get("scene_id", f"scene_{uuid.uuid4().hex[:8]}")

        inferred_env = hint.get("environment_type")
        inferred_ground = hint.get("ground_material")
        cut_timestamps: List[float] = list(hint.get("cut_timestamps", []))

        if video_path and os.path.isfile(video_path) and HAS_CV2:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
                prev_hist = None
                frame_idx = 0
                brightness_vals = []
                edge_vals = []
                while True:
                    ret, frame = cap.read()
                    if not ret or frame_idx > 600:
                        break
                    if frame_idx % max(1, int(fps // 4)) == 0:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        brightness_vals.append(float(np.mean(gray)))
                        edges = cv2.Canny(gray, 80, 180)
                        edge_vals.append(float(np.mean(edges > 0)))
                        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
                        cv2.normalize(hist, hist)
                        if prev_hist is not None:
                            diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                            if diff > 0.48:
                                cut_timestamps.append(round(frame_idx / fps, 3))
                        prev_hist = hist
                    frame_idx += 1
                cap.release()
                if not inferred_env and brightness_vals:
                    avg_b = float(np.mean(brightness_vals))
                    avg_e = float(np.mean(edge_vals)) if edge_vals else 0.08
                    if avg_b < 75.0:
                        inferred_env = EnvironmentType.UNDERGROUND_CAVE.value
                    elif avg_e > 0.12:
                        inferred_env = EnvironmentType.CITY_STREET.value
                    else:
                        inferred_env = EnvironmentType.CASTLE.value

        env_type = inferred_env or EnvironmentType.CASTLE.value
        ground_mat = inferred_ground or GroundMaterial.STONE_SLAB.value
        is_indoor = env_type in {
            EnvironmentType.SMALL_ROOM.value,
            EnvironmentType.LARGE_HALL.value,
            EnvironmentType.CASTLE.value,
            EnvironmentType.UNDERGROUND_CAVE.value,
            EnvironmentType.TUNNEL.value,
            EnvironmentType.METAL_SPACE.value,
        }

        return SceneDescription(
            scene_id=scene_id,
            environment_type=env_type,
            is_indoor=bool(hint.get("is_indoor", is_indoor)),
            weather=hint.get("weather", "clear"),
            scene_scale=hint.get("scene_scale", "large" if env_type != EnvironmentType.SMALL_ROOM.value else "small"),
            ground_material=ground_mat,
            wall_material=hint.get("wall_material", MaterialType.STONE.value),
            major_objects=hint.get("major_objects", ["actor_primary", "weapon_sword", "stone_pillars"]),
            camera_perspective=hint.get("camera_perspective", "third_person_cinematic"),
            shot_scale=hint.get("shot_scale", "medium"),
            camera_distance_m=float(hint.get("camera_distance_m", 3.0)),
            cut_timestamps=cut_timestamps,
        )


class ObjectMaterialRecognition:
    """3.3 材质识别：返回材质的物理谐振、色散系数、拍频、硬度、高频亮度与碎屑频段"""

    def get_material_profile(self, material: str) -> Dict[str, Any]:
        mat_key = str(material).lower().strip()
        if mat_key in MATERIAL_ACOUSTIC_DB:
            return dict(MATERIAL_ACOUSTIC_DB[mat_key])
        return dict(MATERIAL_ACOUSTIC_DB[MaterialType.STEEL.value])

    def compute_collision_pair_profile(self, mat_a: str, mat_b: str) -> Dict[str, Any]:
        pa = self.get_material_profile(mat_a)
        pb = self.get_material_profile(mat_b)
        combined_modes = sorted(list(set(pa["modes_hz"][:4] + pb["modes_hz"][:4])))
        combined_gains = [0.85 ** i for i in range(len(combined_modes))]
        return {
            "primary_material": mat_a,
            "secondary_material": mat_b,
            "modes_hz": combined_modes,
            "mode_gains": combined_gains,
            "decay_s": 0.55 * max(pa["decay_s"], pb["decay_s"]) + 0.45 * min(pa["decay_s"], pb["decay_s"]),
            "hardness": math.sqrt(pa["hardness"] * pb["hardness"]),
            "brightness": 0.6 * max(pa["brightness"], pb["brightness"]) + 0.4 * min(pa["brightness"], pb["brightness"]),
            "dispersion_strength": max(pa.get("dispersion_strength", 0.08), pb.get("dispersion_strength", 0.08)),
            "beating_hz": 0.5 * (pa.get("beating_hz", 4.0) + pb.get("beating_hz", 4.0)),
            "debris_freq_range": (
                min(pa["debris_freq_range"][0], pb["debris_freq_range"][0]),
                max(pa["debris_freq_range"][1], pb["debris_freq_range"][1]),
            ),
        }


class ActionPhaseDetection:
    """3.4 动作阶段识别：将一个完整动作拆解为 8 个标准阶段并生成多层次子事件时间戳"""

    PHASE_WEIGHTS: List[Tuple[ActionPhase, float, float]] = [
        (ActionPhase.PREPARATION, 0.00, 0.12),
        (ActionPhase.ANTICIPATION, 0.12, 0.26),
        (ActionPhase.ACCELERATION, 0.26, 0.45),
        (ActionPhase.MOTION, 0.45, 0.62),
        (ActionPhase.CONTACT, 0.62, 0.66),
        (ActionPhase.IMPACT, 0.66, 0.74),
        (ActionPhase.REACTION, 0.74, 0.88),
        (ActionPhase.RECOVERY, 0.88, 1.00),
    ]

    def decompose_action_phases(
        self,
        action: ActionEvent,
        fps: float = 24.0,
    ) -> List[Dict[str, Any]]:
        t_start = action.start_frame / fps
        t_end = max(t_start + 0.12, action.end_frame / fps)
        total_dur = t_end - t_start
        contact_ts = action.contact_timestamp if action.contact_timestamp > 0.0 else (t_start + 0.64 * total_dur)

        phases: List[Dict[str, Any]] = []
        for phase_enum, r0, r1 in self.PHASE_WEIGHTS:
            p_start = t_start + r0 * total_dur
            p_end = t_start + r1 * total_dur
            if phase_enum in (ActionPhase.CONTACT, ActionPhase.IMPACT):
                p_start = contact_ts if phase_enum == ActionPhase.CONTACT else contact_ts + 0.008
                p_end = p_start + max(0.04, (r1 - r0) * total_dur)
            phases.append({
                "phase": phase_enum.value,
                "start_time": round(p_start, 4),
                "end_time": round(p_end, 4),
                "frame_start": int(round(p_start * fps)),
                "frame_end": int(round(p_end * fps)),
            })
        return phases


class SoundLayerComposer:
    """
    8.2 多阶段微时序声音编排器 (Multi-Stage Micro-Timing Composer)：
    解决传统音效系统“一个动作只响一声”的单薄感。
    例如一次高速拔剑斩击碰撞 (`weapon_clash` / `heavy_chop`)，自动展开为微时序相连的子事件链：
    - Anticipation (-160ms): 衣料/皮甲蓄力拉伸摩擦 (`cloth_rustle`)
    - Acceleration (-65ms): 武器高速挥动破风 (`swing`)
    - Contact (0ms): 武器交击模态铮鸣 (`weapon_clash`)
    - Impact (+4ms): 6层电影级重型冲击与碎屑散落 (`cinematic_impact`)
    - Recovery (+180ms): 人物卸力脚步微移或护具归位 (`cloth_settle`)
    """

    @staticmethod
    def compose_micro_events_for_action(act_dict: Dict[str, Any], decompose_complex: bool = True) -> List[Dict[str, Any]]:
        if not decompose_complex:
            return [act_dict]
        act_type = act_dict.get("action_type", ActionType.SLASH.value)
        ts = float(act_dict.get("contact_timestamp", 0.5))
        vel = float(act_dict.get("velocity", 10.0))
        sub_events: List[Dict[str, Any]] = []

        if act_type in (ActionType.WEAPON_CLASH.value, ActionType.HEAVY_CHOP.value, ActionType.PARRY.value):
            # 1. 蓄力阶段衣料与护腕摩擦 (-140ms)
            if ts >= 0.16:
                sub_events.append({
                    **act_dict,
                    "action_id": f"{act_dict.get('action_id', 'act')}_prep_cloth",
                    "action_type": "cloth_rustle",
                    "action_phase": ActionPhase.ANTICIPATION.value,
                    "contact_timestamp": round(ts - 0.14, 4),
                    "velocity": max(3.0, vel * 0.45),
                    "is_sub_layer": True,
                })
            # 2. 加速挥砍破风 (-55ms)
            if ts >= 0.07:
                sub_events.append({
                    **act_dict,
                    "action_id": f"{act_dict.get('action_id', 'act')}_accel_whoosh",
                    "action_type": ActionType.SWING.value,
                    "action_phase": ActionPhase.ACCELERATION.value,
                    "contact_timestamp": round(ts - 0.055, 4),
                    "velocity": vel * 0.95,
                    "is_sub_layer": True,
                })
            # 3. 核心接触与冲击 (0ms)
            sub_events.append({**act_dict, "action_phase": ActionPhase.CONTACT.value})
            return sub_events

        if act_type == ActionType.ARROW_RELEASE.value:
            # 拉满弓弦木质吱呀 (-240ms) -> 离弦破空 (0ms)
            if ts >= 0.26:
                sub_events.append({
                    **act_dict,
                    "action_id": f"{act_dict.get('action_id', 'act')}_bow_draw",
                    "action_type": ActionType.BOW_DRAW.value,
                    "action_phase": ActionPhase.ANTICIPATION.value,
                    "contact_timestamp": round(ts - 0.24, 4),
                    "velocity": 2.5,
                    "is_sub_layer": True,
                })
            sub_events.append({**act_dict, "action_phase": ActionPhase.CONTACT.value})
            return sub_events

        return [act_dict]


class SoundDirector:
    """
    8.1 & 8.3 AI 电影声音导演：
    - 分析整段视频的叙事节奏与动作强度分布
    - 自动识别高潮冲击点（Climax Impacts / Explosions），并在其前 90~140ms 自动注入“心理声学负空间留白 (Pre-Impact Acoustic Vacuum)”，
      让环境底噪与次要声音瞬间收敛，从而使随后的冲击获得极具戏剧张力的爆发感。
    """

    @staticmethod
    def compute_dramatic_tension_and_vacuum_windows(
        sound_events: List[SoundEvent],
    ) -> List[Dict[str, float]]:
        vacuum_windows: List[Dict[str, float]] = []
        for ev in sound_events:
            if ev.track_name in (TrackType.EXPLOSION.value, TrackType.IMPACT.value) and ev.intensity >= 0.85:
                vac_end = max(0.0, ev.sync_timestamp - 0.008)
                vac_start = max(0.0, vac_end - 0.115)
                if vac_end - vac_start > 0.03:
                    vacuum_windows.append({
                        "trigger_event_id": ev.event_id,
                        "vacuum_start_s": round(vac_start, 4),
                        "vacuum_end_s": round(vac_end, 4),
                        "attenuation_db": -9.5 if ev.track_name == TrackType.EXPLOSION.value else -6.0,
                    })
        return vacuum_windows


class SoundPromptEngine:
    """10.1 自动把视觉动作描述转换为结构化声音设计参数与专业英文/中文生成提示词"""

    @staticmethod
    def build_structured_prompt(
        visual_description: str,
        action_type: str = ActionType.SLASH.value,
        weapon_type: str = WeaponType.LONGSWORD.value,
        primary_material: str = MaterialType.STEEL.value,
        secondary_material: str = MaterialType.STEEL.value,
        velocity: float = 12.0,
        direction: str = "left_to_right",
        environment_type: str = EnvironmentType.CASTLE.value,
    ) -> Dict[str, Any]:
        vel_label = "Ultra-Fast" if velocity >= 16.0 else ("High" if velocity >= 9.0 else "Moderate")
        intensity_label = "Heavy Cinematic" if velocity >= 14.0 else ("Sharp Dynamic" if velocity >= 8.0 else "Subtle")
        prompt_en = (
            f"Cinematic Foley & SFX: {vel_label} {action_type.replace('_', ' ')} with {primary_material} {weapon_type}, "
            f"colliding against {secondary_material}, trajectory {direction.replace('_', ' ')}, "
            f"acoustic space {environment_type.replace('_', ' ')}, close-mic crisp transient, rich modal ring, 48kHz 24-bit."
        )
        return {
            "visual_input": visual_description,
            "Source": f"{primary_material.title()} {weapon_type.title()}",
            "Action": f"{vel_label} {action_type.replace('_', ' ').title()}",
            "Material": f"{primary_material.title()} vs {secondary_material.title()}",
            "Velocity": f"{vel_label} ({velocity:.1f} m/s)",
            "Direction": direction.replace("_", " ").title(),
            "Intensity": intensity_label,
            "Sound_Character": f"Crisp Hertzian Transient + Dispersion Metallic Ring + Aerodynamic Whoosh",
            "Duration": "Adaptive Physical Decay",
            "Spatial_Position": "Camera Relative 3D Binaural",
            "Sync_Event": "Weapon Velocity / Contact Peak",
            "Text_To_Audio_Prompt": prompt_en,
        }


class ReferenceSoundMatcher:
    """10.2 参考音频特征分析与合成参数反演器（分析音色质心、动态斜率、持续时间并映射为合成参数，不克隆受版权保护原声）"""

    @staticmethod
    def analyze_reference_wav(wav_path: str) -> Dict[str, Any]:
        if not os.path.isfile(wav_path):
            raise FileNotFoundError(f"Reference audio file not found: {wav_path}")
        with wave.open(wav_path, "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            signed = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            sig = signed.astype(np.float32) / 8388607.0
        elif sw == 2:
            sig = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
        else:
            sig = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

        if n_ch > 1:
            sig = sig.reshape(-1, n_ch).mean(axis=1)

        dur = len(sig) / max(1, sr)
        spec = np.abs(np.fft.rfft(sig))
        freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
        centroid_hz = float(np.sum(freqs * spec) / max(1e-6, np.sum(spec)))
        rms = float(np.sqrt(np.mean(sig ** 2)))
        peak = float(np.max(np.abs(sig)))
        crest_factor_db = 20.0 * math.log10(max(1e-6, peak) / max(1e-6, rms))

        # v2.1 升级：Wasserstein-1D 最优传输距离特征匹配
        candidate_materials = [
            MaterialType.GLASS.value, MaterialType.STEEL.value,
            MaterialType.IRON.value, MaterialType.STONE.value, MaterialType.WOOD.value
        ]
        inferred_mat = MaterialType.STEEL.value
        if HAS_MATH_PHYSICS and len(sig) > 64:
            best_w1 = 1e9
            for mat_cand in candidate_materials:
                modes = MATERIAL_ACOUSTIC_DB[mat_cand]["modes_hz"][:4]
                t_probe = np.arange(min(len(sig), 2048), dtype=np.float32) / sr
                syn_probe = np.zeros_like(t_probe)
                for f_m in modes:
                    syn_probe += np.sin(2.0 * math.pi * f_m * t_probe)
                w1 = WassersteinOptimalTransportMatcher.compute_wasserstein_1d_spectral_distance(sig[:2048], syn_probe, sr)
                if w1 < best_w1:
                    best_w1 = w1
                    inferred_mat = mat_cand
        else:
            if centroid_hz > 3600.0:
                inferred_mat = MaterialType.GLASS.value
            elif centroid_hz > 2200.0:
                inferred_mat = MaterialType.STEEL.value
            elif centroid_hz > 1400.0:
                inferred_mat = MaterialType.IRON.value
            elif centroid_hz > 800.0:
                inferred_mat = MaterialType.STONE.value
            else:
                inferred_mat = MaterialType.WOOD.value

        return {
            "reference_file": os.path.abspath(wav_path),
            "duration_s": round(dur, 4),
            "spectral_centroid_hz": round(centroid_hz, 1),
            "crest_factor_db": round(crest_factor_db, 2),
            "recommended_synthesis_params": {
                "primary_material": inferred_mat,
                "estimated_velocity": round(float(np.clip(centroid_hz / 180.0, 3.0, 22.0)), 1),
                "estimated_intensity": round(float(np.clip(peak, 0.35, 1.0)), 2),
            },
            "license_compliance": "Analyzed acoustic descriptors only; zero waveform cloning.",
        }


class MotionAudioAnalyzer:
    """3.2 动作声音分析：从视频或结构化动作序列提取精确的 ActionEvent 列表"""

    def __init__(self) -> None:
        self.phase_detector = ActionPhaseDetection()

    def analyze_actions(
        self,
        video_path: Optional[str] = None,
        fps: float = 24.0,
        annotated_actions: Optional[List[Dict[str, Any]]] = None,
    ) -> List[ActionEvent]:
        events: List[ActionEvent] = []
        if annotated_actions:
            for idx, item in enumerate(annotated_actions):
                start_f = int(item.get("start_frame", round(float(item.get("start_time", idx * 0.8)) * fps)))
                end_f = int(item.get("end_frame", round(float(item.get("end_time", (idx + 1) * 0.8)) * fps)))
                contact_ts = float(
                    item.get(
                        "contact_timestamp",
                        item.get("sync_timestamp", (start_f + 0.62 * max(1, end_f - start_f)) / fps),
                    )
                )
                events.append(
                    ActionEvent(
                        action_id=item.get("action_id", f"act_{idx+1:03d}"),
                        actor_id=item.get("actor_id", "actor_01"),
                        action_type=item.get("action_type", ActionType.SLASH.value),
                        start_frame=start_f,
                        end_frame=max(start_f + 2, end_f),
                        action_phase=item.get("action_phase", ActionPhase.IMPACT.value),
                        velocity=float(item.get("velocity", 8.5)),
                        acceleration=float(item.get("acceleration", 22.0)),
                        trajectory=item.get(
                            "trajectory",
                            [
                                {"x": -1.2, "y": 1.4, "z": 2.5},
                                {"x": 0.0, "y": 1.1, "z": 2.2},
                                {"x": 1.2, "y": 0.8, "z": 2.5},
                            ],
                        ),
                        contact_target=item.get("contact_target", "target_01"),
                        contact_timestamp=round(contact_ts, 4),
                        confidence=float(item.get("confidence", 0.96)),
                        weapon_type=item.get("weapon_type", WeaponType.LONGSWORD.value),
                        primary_material=item.get("primary_material", MaterialType.STEEL.value),
                        secondary_material=item.get("secondary_material", MaterialType.STEEL.value),
                        ground_material=item.get("ground_material", GroundMaterial.STONE_SLAB.value),
                        actor_mass_kg=float(item.get("actor_mass_kg", 75.0)),
                        spatial_position=item.get("spatial_position", {"x": 0.0, "y": 0.0, "z": 2.5}),
                        occluded=bool(item.get("occluded", False)),
                        occlusion_factor=float(item.get("occlusion_factor", 0.0)),
                    )
                )
            return events

        if video_path and os.path.isfile(video_path) and HAS_CV2:
            cap = cv2.VideoCapture(video_path)
            if cap.isOpened():
                actual_fps = cap.get(cv2.CAP_PROP_FPS) or fps
                prev_gray = None
                frame_idx = 0
                motion_energies: List[Tuple[int, float, float]] = []
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    small = cv2.resize(frame, (160, 90))
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        flow = cv2.calcOpticalFlowFarneback(
                            prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
                        )
                        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                        mean_v = float(np.mean(mag))
                        center_x = float(np.mean(flow[..., 0]))
                        motion_energies.append((frame_idx, mean_v, center_x))
                    prev_gray = gray
                    frame_idx += 1
                cap.release()

                if motion_energies:
                    vals = np.array([m[1] for m in motion_energies], dtype=np.float32)
                    thresh = float(np.mean(vals) + 1.25 * np.std(vals))
                    last_peak = -12
                    for f_i, mv, cx in motion_energies:
                        if mv >= thresh and (f_i - last_peak) >= int(actual_fps * 0.25):
                            last_peak = f_i
                            act_type = ActionType.WEAPON_CLASH.value if mv > thresh * 1.4 else ActionType.SLASH.value
                            events.append(
                                ActionEvent(
                                    action_id=f"act_cv_{f_i:04d}",
                                    actor_id="actor_cv_01",
                                    action_type=act_type,
                                    start_frame=max(0, f_i - 4),
                                    end_frame=f_i + 6,
                                    velocity=min(25.0, 4.0 + mv * 3.5),
                                    contact_timestamp=round(f_i / actual_fps, 4),
                                    spatial_position={"x": float(np.clip(cx, -3.0, 3.0)), "y": 0.0, "z": 2.5},
                                )
                            )
        return events


# ============================================================================
# 6. 物理动作与电影冲击合成引擎 (v2 Upgraded Engines: Sections 4, 5, 8.4)
# ============================================================================

class AudioVariationEngine:
    """8.4 解决音效重复问题：对同类动作注入确定性种子的多维物理微扰"""

    @staticmethod
    def get_variation_params(seed_key: str, variation_index: int = 0) -> Dict[str, float]:
        digest = hashlib.sha256(f"{seed_key}:{variation_index}".encode("utf-8")).digest()
        u1 = int.from_bytes(digest[0:4], "little") / 0xFFFFFFFF
        u2 = int.from_bytes(digest[4:8], "little") / 0xFFFFFFFF
        u3 = int.from_bytes(digest[8:12], "little") / 0xFFFFFFFF
        u4 = int.from_bytes(digest[12:16], "little") / 0xFFFFFFFF

        base_pitch = 0.91 + 0.18 * u1
        base_formant = 0.88 + 0.24 * u2

        # v2.1 升级：保辛几何变奏映射 (Symplectic Phase-Space Mapping)
        if HAS_MATH_PHYSICS and variation_index > 0:
            # 在相空间中沿保辛轨道步进，保证多轮重复动作微扰的李雅普诺夫稳定性与能量测度不变
            step = 0.03 * (variation_index % 7)
            q_p, p_p = SymplecticAudioVariationIntegrator.step_symplectic_map(base_pitch - 1.0, 0.05 * (u3 - 0.5), step_size=step)
            final_pitch = float(np.clip(1.0 + q_p, 0.85, 1.18))
        else:
            final_pitch = base_pitch

        return {
            "pitch_shift": round(final_pitch, 4),
            "formant_shift": round(base_formant, 4),
            "duration_scale": round(0.92 + 0.16 * u3, 4),
            "transient_jitter_db": round(-1.5 + 3.0 * u4, 2),
            "rng_seed": int.from_bytes(digest[16:20], "little"),
        }


class WeaponSoundEngine:
    """
    4.1 & 4.2 武器物理声音引擎 (v2 升级版)：
    - 支持：拔剑、收剑（含粘滑摩擦 Stick-Slip 与吞口锁扣声）、挥剑、快速斩击、重劈、刺击破风、
      弓箭拉弦 (`bow_draw` 木弓吱呀声)、弓箭发射 (`arrow_release` 弦振 Twang + 羽箭破风)、
      武器掉落 (`weapon_drop` 多次几何弹跳衰减序列)、武器格挡与碰撞（赫兹接触瞬态 + 欧拉梁色散啾声 + 双峰剑鸣拍频 + 柄木阻尼）。
    """

    def __init__(self, material_engine: ObjectMaterialRecognition) -> None:
        self.material_engine = material_engine

    def synthesize_weapon_sound(
        self,
        action_type: str,
        weapon_type: str = WeaponType.LONGSWORD.value,
        primary_material: str = MaterialType.STEEL.value,
        secondary_material: str = MaterialType.STEEL.value,
        velocity: float = 10.0,
        intensity: float = 0.85,
        duration: Optional[float] = None,
        sample_rate: int = 48000,
        variation_idx: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        w_spec = WEAPON_PHYSICS_DB.get(weapon_type, WEAPON_PHYSICS_DB[WeaponType.LONGSWORD.value])
        var = AudioVariationEngine.get_variation_params(f"{action_type}_{weapon_type}_{primary_material}", variation_idx)
        rng = np.random.default_rng(var["rng_seed"])

        vel_norm = float(np.clip(velocity / 12.0, 0.25, 2.2))
        mat_profile = self.material_engine.compute_collision_pair_profile(primary_material, secondary_material)
        layers_meta: List[Dict[str, Any]] = []

        # 1) 弓箭拉弦与箭矢离弦 (Bow Draw & Arrow Release)
        if action_type == ActionType.BOW_DRAW.value:
            dur = (duration or 0.45) * var["duration_scale"]
            num_samples = max(256, int(dur * sample_rate))
            # 木质弓臂弯曲的粘滑吱呀声 (Wood Stave Stick-Slip Creak) + 皮革握把拉伸
            creak = DSPPrimitives.stick_slip_friction(
                num_samples, sample_rate,
                slip_rate_hz=48.0 * var["pitch_shift"],
                irregularity=0.42,
                resonance_band=(260.0, 1850.0),
                rng=rng,
            )
            env = np.maximum(0.0, np.sin(np.linspace(0.0, math.pi, num_samples, dtype=np.float32))) ** 1.4
            sig = creak * env * intensity
            return self._normalize_safely(sig, 0.72), [{"layer": "Bow Wood Stave Stick-Slip Creak"}, {"layer": "String Tension Draw"}]

        if action_type == ActionType.ARROW_RELEASE.value:
            dur = (duration or 0.38) * var["duration_scale"]
            num_samples = max(256, int(dur * sample_rate))
            # 弓弦阻尼弹振 (Bowstring Twang: 基频 ~135Hz + 泛音快速衰减) + 箭羽擦过弓把 + 高速破风
            twang = DSPPrimitives.modal_resonator_bank(
                num_samples, sample_rate,
                modes_hz=[138.0, 276.0, 418.0, 560.0, 840.0],
                mode_gains=[1.0, 0.75, 0.45, 0.25, 0.12],
                decay_s=0.14,
                dispersion_strength=0.08,
                beating_hz=2.5,
                pitch_scale=var["pitch_shift"],
                rng=rng,
            )
            arrow_whoosh = DSPPrimitives.dynamic_formant_whoosh(
                num_samples, sample_rate,
                start_freq_hz=2400.0, peak_freq_hz=3800.0, end_freq_hz=680.0,
                peak_ratio=0.22, q_factor=5.2, blade_width_m=0.015, rng=rng,
            )
            sig = (0.65 * twang + 0.80 * arrow_whoosh) * intensity
            return self._normalize_safely(sig, 0.88), [
                {"layer": "Bowstring Karplus-Modal Twang"},
                {"layer": "Arrow Fletching Scrape & Supersonic Zip"},
            ]

        # 2) 武器掉落地面多次几何弹跳 (Weapon Drop Multi-Bounce Sequence)
        if action_type == ActionType.WEAPON_DROP.value:
            dur = (duration or 0.92) * var["duration_scale"]
            num_samples = max(512, int(dur * sample_rate))
            sig = np.zeros(num_samples, dtype=np.float32)
            bounce_times_r = [0.02, 0.36, 0.58, 0.73, 0.83]
            bounce_gains = [1.0, 0.58, 0.34, 0.19, 0.10]
            for b_idx, (r_t, b_g) in enumerate(zip(bounce_times_r, bounce_gains)):
                pos = int(r_t * num_samples)
                b_len = num_samples - pos
                if b_len < 64:
                    continue
                pulse = DSPPrimitives.hertzian_contact_pulse(b_len, sample_rate, 0.002, mat_profile["hardness"], rng=rng)
                ring = DSPPrimitives.modal_resonator_bank(
                    b_len, sample_rate,
                    modes_hz=mat_profile["modes_hz"],
                    mode_gains=mat_profile["mode_gains"],
                    decay_s=mat_profile["decay_s"] * (0.75 ** b_idx),
                    pitch_scale=var["pitch_shift"] * (1.0 + 0.02 * b_idx),
                    dispersion_strength=mat_profile["dispersion_strength"],
                    beating_hz=mat_profile["beating_hz"],
                    rng=rng,
                )
                sig[pos:] += b_g * (0.45 * pulse + 0.85 * ring)
            return self._normalize_safely(sig * intensity, 0.86), [{"layer": "Multi-Bounce Geometric Impact Decay", "bounces": 5}]

        # 3) 拔剑 / 收剑 (Draw / Sheathe with Stick-Slip Metallic Scrape)
        if action_type in (ActionType.DRAW_WEAPON.value, ActionType.SHEATHE_WEAPON.value):
            is_draw = action_type == ActionType.DRAW_WEAPON.value
            dur = (duration or (0.48 if is_draw else 0.44)) * var["duration_scale"]
            num_samples = max(256, int(dur * sample_rate))

            f_start, f_end = (950.0, 3600.0) if is_draw else (3100.0, 720.0)
            scrape_whoosh = DSPPrimitives.dynamic_formant_whoosh(
                num_samples, sample_rate,
                f_start * var["formant_shift"],
                0.5 * (f_start + f_end) * var["formant_shift"],
                f_end * var["formant_shift"],
                peak_ratio=0.72 if is_draw else 0.35,
                q_factor=6.2,
                blade_width_m=w_spec["blade_width_m"],
                rng=rng,
            )
            # 刀身与鞘口金属吞口的微观粘滑摩擦纹理
            stick_slip = DSPPrimitives.stick_slip_friction(
                num_samples, sample_rate,
                slip_rate_hz=320.0 * vel_norm,
                irregularity=0.28,
                resonance_band=(1200.0, 6800.0),
                rng=rng,
            )
            ring = DSPPrimitives.modal_resonator_bank(
                num_samples, sample_rate,
                mat_profile["modes_hz"],
                mat_profile["mode_gains"],
                decay_s=mat_profile["decay_s"] * w_spec["ring_factor"] * (1.18 if is_draw else 0.42),
                pitch_scale=var["pitch_shift"] * (1.15 / max(0.5, w_spec["length_m"]) ** 0.35),
                dispersion_strength=mat_profile["dispersion_strength"],
                beating_hz=mat_profile["beating_hz"],
                rng=rng,
            )
            if not is_draw:
                # 归鞘末端剑格吞口清脆碰撞锁扣声 (Hilt Guard Collar Lock Click)
                click_pos = int(0.76 * num_samples)
                click_len = min(num_samples - click_pos, int(0.065 * sample_rate))
                if click_len > 16:
                    click_pulse = DSPPrimitives.hertzian_contact_pulse(click_len, sample_rate, 0.0018, 0.92, rng=rng)
                    click_ring = DSPPrimitives.modal_resonator_bank(
                        click_len, sample_rate, [580.0, 1420.0, 3100.0], [1.0, 0.7, 0.4], 0.04, rng=rng
                    )
                    ring[click_pos:click_pos + click_len] += 1.35 * (click_pulse + click_ring)

            sig = (0.48 * scrape_whoosh + 0.28 * stick_slip + 0.68 * ring) * intensity
            layers_meta = [
                {"layer": "Scabbard Formant Slide", "gain": 0.48},
                {"layer": "Stick-Slip Micro-Asperity Scrape", "gain": 0.28},
                {"layer": "Blade Twin-Mode Zing" if is_draw else "Hilt Collar Lock Click", "gain": 0.68},
            ]
            return self._normalize_safely(sig), layers_meta

        # 4) 挥剑 / 快速斩击 / 重型劈砍 / 刺击破风 / 武器旋转
        if action_type in (
            ActionType.SWING.value,
            ActionType.SLASH.value,
            ActionType.HEAVY_CHOP.value,
            ActionType.THRUST.value,
            ActionType.WEAPON_SPIN.value,
            ActionType.THROW_OBJECT.value,
        ):
            base_dur = max(0.18, min(0.75, 0.38 / (vel_norm ** 0.45) * (w_spec["length_m"] / 1.1)))
            if action_type == ActionType.HEAVY_CHOP.value:
                base_dur *= 1.35
            elif action_type == ActionType.THRUST.value:
                base_dur *= 0.72
            dur = (duration or base_dur) * var["duration_scale"]
            num_samples = max(256, int(dur * sample_rate))

            fc = w_spec["whoosh_center_hz"] * vel_norm * var["formant_shift"]
            if action_type == ActionType.THRUST.value:
                fc *= 1.48
            elif action_type == ActionType.HEAVY_CHOP.value:
                fc *= 0.66

            whoosh = DSPPrimitives.dynamic_formant_whoosh(
                num_samples,
                sample_rate,
                start_freq_hz=max(85.0, 0.40 * fc),
                peak_freq_hz=min(sample_rate * 0.42, 1.58 * fc),
                end_freq_hz=max(65.0, 0.28 * fc),
                peak_ratio=0.58 if action_type != ActionType.THRUST.value else 0.40,
                q_factor=5.0 if action_type == ActionType.THRUST.value else 3.4,
                blade_width_m=w_spec["blade_width_m"],
                rng=rng,
            )

            blade_hum = DSPPrimitives.modal_resonator_bank(
                num_samples,
                sample_rate,
                modes_hz=mat_profile["modes_hz"][:3],
                mode_gains=[0.22, 0.15, 0.08],
                decay_s=dur * 0.65,
                pitch_scale=var["pitch_shift"],
                dispersion_strength=0.04,
                beating_hz=mat_profile["beating_hz"],
                rng=rng,
            )
            sub_freq = np.linspace(98.0, 36.0, num_samples, dtype=np.float32)
            sub_env = np.maximum(0.0, np.sin(np.linspace(0.0, math.pi, num_samples, dtype=np.float32))) ** 2.0
            sub_weight = (w_spec["mass_kg"] / 2.0) * 0.38 * sub_env * np.sin(2.0 * math.pi * np.cumsum(sub_freq) / sample_rate)

            sig = (0.85 * whoosh + 0.24 * blade_hum + 0.42 * sub_weight) * intensity
            layers_meta = [
                {"layer": "Overlap-Add Aerodynamic Whoosh & Vortex Edge Tone", "center_hz": round(fc, 1)},
                {"layer": "Blade Edge Modal Hum", "material": primary_material},
                {"layer": "Mass Air Displacement", "weapon_mass_kg": w_spec["mass_kg"]},
            ]
            return self._normalize_safely(sig), layers_meta

        # 5) 武器格挡 / 刀剑碰撞 (Parry / Clash with Hertzian Contact + Euler-Bernoulli Dispersion + Hilt Wood Thud)
        dur = (duration or max(0.38, mat_profile["decay_s"] * 1.40)) * var["duration_scale"]
        num_samples = max(256, int(dur * sample_rate))
        t = np.arange(num_samples, dtype=np.float32) / sample_rate

        lead_samples = min(num_samples // 4, int(0.035 * sample_rate))
        sig = np.zeros(num_samples, dtype=np.float32)
        if lead_samples > 32:
            lead_whoosh = DSPPrimitives.dynamic_formant_whoosh(
                lead_samples, sample_rate, 380.0, 1280.0, 950.0, peak_ratio=0.85, q_factor=3.5, rng=rng
            )
            sig[:lead_samples] += 0.35 * lead_whoosh

        # 赫兹非线性刚度接触脉冲 + 微观碎裂噪波
        hertz_pulse = DSPPrimitives.hertzian_contact_pulse(
            num_samples, sample_rate, contact_duration_s=0.0022, hardness=mat_profile["hardness"], rng=rng
        )
        sig += 0.95 * hertz_pulse

        # 欧拉梁色散模态共振 + 双生模态剑鸣拍频
        pitch_factor = var["pitch_shift"] * (1.15 / (w_spec["length_m"] ** 0.3))
        modal_ring = DSPPrimitives.modal_resonator_bank(
            num_samples,
            sample_rate,
            modes_hz=mat_profile["modes_hz"],
            mode_gains=mat_profile["mode_gains"],
            decay_s=mat_profile["decay_s"] * w_spec["ring_factor"],
            inharmonicity=0.022 if primary_material != secondary_material else 0.012,
            pitch_scale=pitch_factor,
            dispersion_strength=mat_profile["dispersion_strength"],
            beating_hz=mat_profile["beating_hz"],
            rng=rng,
        )
        sig += 0.92 * modal_ring

        # 剑柄护手与手掌吸收耦合的中低频闷响 (Hilt & Tang Coupling Thump, 180~380Hz 短促阻尼)
        hilt_thump = DSPPrimitives.modal_resonator_bank(
            num_samples, sample_rate, [195.0, 340.0, 520.0], [0.65, 0.45, 0.25], decay_s=0.032, rng=rng
        )
        body_freq = np.linspace(210.0, 55.0, num_samples, dtype=np.float32)
        body_env = np.exp(-t / max(0.025, 0.045 * (w_spec["mass_kg"] / 1.5)))
        body_thump = 0.52 * body_env * np.sin(2.0 * math.pi * np.cumsum(body_freq) / sample_rate)
        sig += (0.45 * hilt_thump + body_thump).astype(np.float32)

        sig *= intensity
        layers_meta = [
            {"layer": "Hertzian Contact Non-Linear Transient", "hardness": round(mat_profile["hardness"], 2)},
            {"layer": "Euler-Bernoulli Dispersive Twin-Mode Ring", "beating_hz": mat_profile["beating_hz"]},
            {"layer": "Hilt Wood/Leather Damping & Mass Thump", "mass_kg": w_spec["mass_kg"]},
        ]
        return self._normalize_safely(sig), layers_meta

    @staticmethod
    def _normalize_safely(sig: np.ndarray, target_peak: float = 0.88) -> np.ndarray:
        peak = float(np.max(np.abs(sig))) if len(sig) > 0 else 0.0
        if peak > 1e-6:
            sig = sig * (target_peak / peak)
        return np.tanh(sig * 1.05).astype(np.float32)


class FootstepEngine:
    """
    4.3 脚步与落地音效引擎 (v2 三阶段生物力学升级版)：
    真实人类脚步包含三个紧密衔接的物理阶段：
    - Phase 1: Heel Strike (0 ~ 25ms) 脚跟触地低频撞击 + 材质瞬态敲击
    - Phase 2: Midfoot Weight Transfer (25 ~ 85ms) 足弓承重挤压颗粒簇（雪地冰晶咯吱、碎石相互碾压、水面 Minnaert 气泡共振）
    - Phase 3: Toe-Off Scuff (85 ~ 160ms) 前掌蹬地离地高频微擦声
    """

    GROUND_SPECTRA: Dict[str, Dict[str, Any]] = {
        GroundMaterial.STONE_SLAB.value: {"band": (350.0, 4800.0), "sub_hz": 105.0, "grit_density": 8, "decay_s": 0.065},
        GroundMaterial.WOOD_FLOOR.value: {"band": (140.0, 2200.0), "sub_hz": 78.0, "grit_density": 5, "decay_s": 0.115},
        GroundMaterial.GRASS.value: {"band": (800.0, 6500.0), "sub_hz": 68.0, "grit_density": 22, "decay_s": 0.085},
        GroundMaterial.SAND.value: {"band": (1100.0, 7200.0), "sub_hz": 62.0, "grit_density": 30, "decay_s": 0.105},
        GroundMaterial.SNOW.value: {"band": (1400.0, 9200.0), "sub_hz": 70.0, "grit_density": 38, "decay_s": 0.125},
        GroundMaterial.WATER.value: {"band": (500.0, 7800.0), "sub_hz": 90.0, "grit_density": 26, "decay_s": 0.210},
        GroundMaterial.METAL_FLOOR.value: {"band": (420.0, 6200.0), "sub_hz": 125.0, "grit_density": 6, "decay_s": 0.160},
        GroundMaterial.MUD.value: {"band": (280.0, 3800.0), "sub_hz": 65.0, "grit_density": 20, "decay_s": 0.145},
        GroundMaterial.TILE.value: {"band": (650.0, 6800.0), "sub_hz": 135.0, "grit_density": 5, "decay_s": 0.055},
        GroundMaterial.GRAVEL.value: {"band": (950.0, 8500.0), "sub_hz": 85.0, "grit_density": 42, "decay_s": 0.115},
    }

    def synthesize_footstep(
        self,
        action_type: str = ActionType.WALK.value,
        ground_material: str = GroundMaterial.STONE_SLAB.value,
        actor_mass_kg: float = 75.0,
        velocity: float = 2.0,
        intensity: float = 0.70,
        sample_rate: int = 48000,
        step_index: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        spec = self.GROUND_SPECTRA.get(ground_material, self.GROUND_SPECTRA[GroundMaterial.STONE_SLAB.value])
        var = AudioVariationEngine.get_variation_params(f"footstep_{ground_material}_{action_type}", step_index)
        rng = np.random.default_rng(var["rng_seed"])

        is_landing = action_type in (ActionType.LAND.value, ActionType.JUMP.value)
        dur = (0.30 if is_landing else 0.18) * var["duration_scale"]
        num_samples = max(256, int(dur * sample_rate))
        t = np.arange(num_samples, dtype=np.float32) / sample_rate

        mass_factor = float(np.clip(actor_mass_kg / 75.0, 0.5, 2.0))
        speed_factor = float(np.clip(velocity / 3.0, 0.5, 2.5))

        # Phase 1: Heel Strike (脚跟赫兹接触瞬态 + 空腔低频沉降)
        f0 = spec["sub_hz"] * var["pitch_shift"] / (mass_factor ** 0.25)
        heel_env = np.exp(-t / (spec["decay_s"] * (1.35 if is_landing else 0.85)))
        heel_thud = mass_factor * heel_env * np.sin(2.0 * math.pi * f0 * np.exp(-t * 8.0) * t)
        heel_click = DSPPrimitives.hertzian_contact_pulse(
            num_samples, sample_rate, 0.0028, 0.75 if ground_material in ("stone_slab", "tile", "metal_floor") else 0.35, rng=rng
        )

        # Phase 2: Midfoot Weight Transfer (足弓承重颗粒碾压 / 雪地冰晶吱呀 / 水面气泡)
        grit_sig = np.zeros(num_samples, dtype=np.float32)
        n_grains = int(spec["grit_density"] * (1.8 if is_landing else 1.0))
        for _ in range(n_grains):
            pos = int(rng.uniform(0.04, 0.58 if not is_landing else 0.68) * num_samples)
            g_len = min(num_samples - pos, max(16, int(rng.uniform(0.004, 0.016) * sample_rate)))
            if g_len > 8:
                grain = DSPPrimitives.pink_noise(g_len, rng=rng)
                g_env = np.hanning(g_len).astype(np.float32)
                grit_sig[pos:pos + g_len] += rng.uniform(0.35, 1.0) * grain * g_env

        low_f = spec["band"][0] * var["formant_shift"]
        high_f = min(sample_rate * 0.45, spec["band"][1] * var["formant_shift"])
        grit_filtered = DSPPrimitives.biquad_filter(grit_sig, (low_f, high_f), sample_rate, btype="band")

        # v2.1 升级：多相流 Prosperetti 气泡脉动与 Weibull-Poisson 颗粒雪崩
        surface_special = np.zeros(num_samples, dtype=np.float32)
        if ground_material == GroundMaterial.WATER.value:
            if HAS_MATH_PHYSICS:
                for b_i in range(8):
                    pos = int(rng.uniform(0.05, 0.78) * num_samples)
                    rem = num_samples - pos
                    if rem > 64:
                        b_pulse = GranularMultiphaseAcousticEngine.simulate_prosperetti_bubble_pulse(
                            rem, sample_rate, radius_mm=rng.uniform(1.2, 5.5), depth_m=0.06, rng=rng
                        )
                        surface_special[pos:] += rng.uniform(0.35, 0.85) * b_pulse
            else:
                for _ in range(10):
                    b_pos = int(rng.uniform(0.08, 0.75) * num_samples)
                    b_len = min(num_samples - b_pos, int(rng.uniform(0.012, 0.032) * sample_rate))
                    if b_len > 16:
                        bf0 = rng.uniform(480.0, 1650.0)
                        b_freq = np.linspace(bf0, bf0 * 1.65, b_len, dtype=np.float32)
                        b_env = np.sin(np.linspace(0.0, math.pi, b_len, dtype=np.float32))
                        surface_special[b_pos:b_pos + b_len] += 0.35 * b_env * np.sin(2.0 * math.pi * np.cumsum(b_freq) / sample_rate)
        elif ground_material in (GroundMaterial.SNOW.value, GroundMaterial.GRAVEL.value, GroundMaterial.SAND.value):
            if HAS_MATH_PHYSICS:
                n_grains = 40 if ground_material == GroundMaterial.GRAVEL.value else 25
                weibull_sig = GranularMultiphaseAcousticEngine.simulate_weibull_granular_avalanche(
                    num_samples, sample_rate, num_grains=n_grains, weibull_shape_k=1.65, rng=rng
                )
                surface_special = 0.55 * weibull_sig
            else:
                surface_special = 0.45 * DSPPrimitives.stick_slip_friction(
                    num_samples, sample_rate, slip_rate_hz=260.0, resonance_band=(1600.0, 7500.0), rng=rng
                )

        # Phase 3: Toe-Off Scuff (前脚掌蹬地离地微擦声，位于步态周期 55%~90%)
        toe_start = int(0.52 * num_samples)
        toe_len = num_samples - toe_start
        toe_scuff = np.zeros(num_samples, dtype=np.float32)
        if toe_len > 32:
            scuff_noise = DSPPrimitives.pink_noise(toe_len, rng=rng)
            scuff_filt = DSPPrimitives.biquad_filter(scuff_noise, (low_f * 1.2, high_f), sample_rate, btype="band")
            toe_scuff[toe_start:] = 0.32 * scuff_filt * np.hanning(toe_len).astype(np.float32)

        plate_ring = np.zeros(num_samples, dtype=np.float32)
        if ground_material in (GroundMaterial.METAL_FLOOR.value, GroundMaterial.WOOD_FLOOR.value):
            mat_key = MaterialType.IRON.value if ground_material == GroundMaterial.METAL_FLOOR.value else MaterialType.WOOD.value
            m_prof = MATERIAL_ACOUSTIC_DB[mat_key]
            plate_ring = 0.45 * DSPPrimitives.modal_resonator_bank(
                num_samples, sample_rate, m_prof["modes_hz"][:3], m_prof["mode_gains"][:3],
                decay_s=spec["decay_s"], pitch_scale=var["pitch_shift"], rng=rng
            )

        sig = (
            0.72 * heel_thud
            + 0.35 * heel_click
            + 0.62 * grit_filtered * speed_factor
            + surface_special
            + toe_scuff
            + plate_ring
        ) * intensity
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-6:
            sig = sig * (min(0.86, 0.56 * intensity * speed_factor) / peak)
        layers = [
            {"layer": "Phase 1: Heel Strike & Hertzian Contact", "ground": ground_material},
            {"layer": "Phase 2: Midfoot Weight Transfer & Granular Crunch", "grains": n_grains},
            {"layer": "Phase 3: Toe-Off Scuff", "mass_kg": actor_mass_kg},
        ]
        return sig.astype(np.float32), layers


class ClothSoundEngine:
    """4.4 衣物与护具物理摩擦音效引擎：基于粉红噪声经纬摩擦调制 + 皮革粘滑吱呀 + 锁子甲微碰"""

    def synthesize_cloth_movement(
        self,
        material: str = MaterialType.CLOTH.value,
        has_armor_trim: bool = False,
        velocity: float = 4.0,
        duration: float = 0.26,
        intensity: float = 0.45,
        sample_rate: int = 48000,
        variation_idx: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        var = AudioVariationEngine.get_variation_params(f"cloth_{material}_{has_armor_trim}", variation_idx)
        rng = np.random.default_rng(var["rng_seed"])

        dur = max(0.10, duration * var["duration_scale"])
        num_samples = max(256, int(dur * sample_rate))

        pink = DSPPrimitives.pink_noise(num_samples, rng=rng)
        band = (900.0 * var["formant_shift"], min(sample_rate * 0.44, 6500.0 * var["formant_shift"]))
        if material == MaterialType.LEATHER.value:
            band = (350.0 * var["formant_shift"], 2800.0 * var["formant_shift"])
        rustle = DSPPrimitives.biquad_filter(pink, band, sample_rate, btype="band")

        t_norm = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
        env = (np.maximum(0.0, np.sin(math.pi * t_norm)) ** 1.6) * (0.7 + 0.3 * np.sin(3.0 * math.pi * t_norm))
        sig = rustle * env

        if material == MaterialType.LEATHER.value:
            creak = DSPPrimitives.stick_slip_friction(
                num_samples, sample_rate, slip_rate_hz=85.0, resonance_band=(320.0, 1450.0), rng=rng
            )
            sig += 0.35 * creak * env

        if has_armor_trim:
            clink = DSPPrimitives.modal_resonator_bank(
                num_samples, sample_rate,
                modes_hz=[2200.0, 4150.0, 6900.0],
                mode_gains=[0.25, 0.18, 0.12],
                decay_s=0.055,
                pitch_scale=var["pitch_shift"],
                beating_hz=8.0,
                rng=rng,
            )
            sig += 0.35 * clink

        peak = float(np.max(np.abs(sig)))
        if peak > 1e-6:
            sig = sig * (min(0.65, 0.35 * intensity * min(2.0, velocity / 3.0)) / peak)
        return sig.astype(np.float32), [{"layer": "Pink-Noise Fabric Weave Friction", "material": material, "armor_trim": has_armor_trim}]


class BodyImpactEngine:
    """
    4.5 独立身体碰撞音效引擎 (`BodyImpactEngine`)：
    专门处理：拳击 (`punch`)、踢击 (`kick`)、身体撞击 (`body_impact`)、跌倒 (`object_fall`)、撞墙。
    物理层拆解：
    - Layer 1: 高速挥拳/踢腿前置破风 (Pre-Strike Whoosh)
    - Layer 2: 表皮/衣物瞬态脆响 (Skin/Leather Slap Crack 1.2kHz~5.5kHz)
    - Layer 3: 胸腔/肌肉组织低频空腔共鸣 (Thoracic Cavity Resonance 85Hz~145Hz)
    - Layer 4: 倒地二次肢体与护具散落声 (Secondary Limb & Gear Settle)
    """

    def synthesize_body_impact(
        self,
        action_type: str = ActionType.PUNCH.value,
        actor_mass_kg: float = 80.0,
        velocity: float = 9.0,
        intensity: float = 0.85,
        wearing_armor: bool = False,
        sample_rate: int = 48000,
        variation_idx: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        var = AudioVariationEngine.get_variation_params(f"body_{action_type}_{wearing_armor}", variation_idx)
        rng = np.random.default_rng(var["rng_seed"])

        is_heavy_fall = action_type in (ActionType.BODY_IMPACT.value, ActionType.OBJECT_FALL.value)
        dur = (0.52 if is_heavy_fall else 0.32) * var["duration_scale"]
        num_samples = max(256, int(dur * sample_rate))
        t = np.arange(num_samples, dtype=np.float32) / sample_rate

        # 1. 前置挥拳/踢腿短促破风 (28ms)
        lead_n = min(num_samples // 4, int(0.028 * sample_rate))
        sig = np.zeros(num_samples, dtype=np.float32)
        if lead_n > 24:
            whoosh = DSPPrimitives.dynamic_formant_whoosh(
                lead_n, sample_rate, 220.0, 680.0, 340.0, peak_ratio=0.8, q_factor=2.5, rng=rng
            )
            sig[:lead_n] += 0.35 * whoosh

        # 2. 皮肉/皮革接触脆响 (Slap Transient)
        slap_pulse = DSPPrimitives.hertzian_contact_pulse(
            num_samples, sample_rate, contact_duration_s=0.0032, hardness=0.58 if action_type == ActionType.PUNCH.value else 0.48, rng=rng
        )
        slap_noise = DSPPrimitives.pink_noise(num_samples, rng=rng) * np.exp(-t / 0.014).astype(np.float32)
        slap_band = DSPPrimitives.biquad_filter(slap_noise, (950.0, 5400.0), sample_rate, btype="band")

        # 3. 胸腔与肌肉空腔低频共鸣 (Thoracic Cavity Thud)
        mass_scale = float(np.clip(actor_mass_kg / 75.0, 0.6, 1.8))
        chest_f0 = (115.0 if action_type == ActionType.PUNCH.value else 82.0) / (mass_scale ** 0.3) * var["pitch_shift"]
        chest_freq = np.linspace(chest_f0 * 1.4, chest_f0 * 0.65, num_samples, dtype=np.float32)
        chest_env = np.exp(-t / (0.095 if is_heavy_fall else 0.055)).astype(np.float32)
        chest_thud = 0.90 * chest_env * np.sin(2.0 * math.pi * np.cumsum(chest_freq) / sample_rate).astype(np.float32)

        sig += 0.65 * slap_pulse + 0.55 * slap_band + chest_thud

        # 4. 若为全身摔倒或穿戴盔甲，叠加 ~140ms 处的二次肢体触地与甲片碰撞
        if is_heavy_fall or wearing_armor:
            sec_pos = int(0.32 * num_samples)
            sec_len = num_samples - sec_pos
            if sec_len > 64:
                armor_ring = DSPPrimitives.modal_resonator_bank(
                    sec_len, sample_rate, [480.0, 1120.0, 2650.0], [0.5, 0.35, 0.2], decay_s=0.08, rng=rng
                )
                sig[sec_pos:] += 0.42 * armor_ring

        sig *= intensity
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-6:
            sig = sig * (min(0.90, 0.82 * intensity) / peak)
        return np.tanh(sig * 1.08).astype(np.float32), [
            {"layer": "Skin/Leather Contact Slap Transient"},
            {"layer": "Thoracic Cavity & Muscle Mass Thud", "chest_f0_hz": round(chest_f0, 1)},
            {"layer": "Secondary Limb/Armor Settle", "active": is_heavy_fall or wearing_armor},
        ]


class ImpactCore:
    """
    5.1 电影级六层冲击音效核心 (v2 升级版：加入前置反向吸音 Pre-Impact Suction 与独立层权重控制)
    Layer 1: Transient (赫兹接触高频瞬态)
    Layer 2: Body Impact (中低频物体重量感)
    Layer 3: Sub Impact (超低频相位锁定下潜能量)
    Layer 4: Debris (材质碎屑飞溅颗粒簇)
    Layer 5: Resonance (色散双峰模态共振尾音)
    Layer 6: Cinematic Enhancement (前置反向吸音 Reverse Suction + 冲击波空气排开)
    """

    def __init__(self, material_engine: ObjectMaterialRecognition) -> None:
        self.material_engine = material_engine

    def synthesize_six_layer_impact(
        self,
        primary_material: str = MaterialType.STEEL.value,
        secondary_material: str = MaterialType.STONE.value,
        intensity: float = 0.90,
        preset: str = CinematicPreset.HOLLYWOOD_ACTION.value,
        duration: float = 0.85,
        sample_rate: int = 48000,
        variation_idx: int = 0,
        layer_weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        prof = self.material_engine.compute_collision_pair_profile(primary_material, secondary_material)
        p_cfg = CINEMATIC_PRESET_PROFILES.get(preset, CINEMATIC_PRESET_PROFILES[CinematicPreset.HOLLYWOOD_ACTION.value])
        var = AudioVariationEngine.get_variation_params(f"impact_{primary_material}_{secondary_material}", variation_idx)
        rng = np.random.default_rng(var["rng_seed"])
        weights = layer_weights or {}

        dur = max(0.32, duration * var["duration_scale"])
        num_samples = max(512, int(dur * sample_rate))
        # 预留 45ms 前置反向吸音导引区 (Pre-Impact Reverse Swell)
        pre_samples = int(0.045 * sample_rate)
        main_samples = num_samples - pre_samples
        t = np.arange(main_samples, dtype=np.float32) / sample_rate

        # Layer 1: Transient (赫兹非线性刚度脉冲 + 高频断裂噪波)
        l1_main = DSPPrimitives.hertzian_contact_pulse(main_samples, sample_rate, 0.0022, prof["hardness"], rng=rng)
        n_t = min(main_samples, int(0.015 * sample_rate))
        t_noise = DSPPrimitives.pink_noise(n_t, rng=rng)
        t_filt = DSPPrimitives.biquad_filter(t_noise, (1200.0, min(sample_rate * 0.46, 11500.0)), sample_rate, btype="band")
        l1_main[:n_t] += p_cfg["transient_sharpness"] * prof["hardness"] * t_filt * np.exp(-np.linspace(0, 8.5, n_t, dtype=np.float32))
        l1 = np.pad(l1_main, (pre_samples, 0)) * float(weights.get("transient", 1.0))

        # Layer 2: Body Impact (80 ~ 320 Hz 中低频主体撞击)
        body_f = np.linspace(260.0 * var["pitch_shift"], 72.0, main_samples, dtype=np.float32)
        body_env = np.exp(-t / 0.085).astype(np.float32)
        l2_main = 0.85 * body_env * np.sin(2.0 * math.pi * np.cumsum(body_f) / sample_rate).astype(np.float32)
        l2 = np.pad(l2_main, (pre_samples, 0)) * float(weights.get("body", 1.0))

        # Layer 3: Sub Impact (28 ~ 75 Hz 超低频能量爆发 + 二次谐波饱和增强小扬声器可听度)
        sub_f = np.linspace(78.0, 29.0, main_samples, dtype=np.float32)
        sub_env = np.exp(-t / (0.26 * max(0.6, intensity))).astype(np.float32)
        sub_phase = 2.0 * math.pi * np.cumsum(sub_f) / sample_rate
        l3_main = p_cfg["sub_boost"] * 0.90 * sub_env * (
            0.82 * np.sin(sub_phase) + 0.18 * np.sin(2.0 * sub_phase)
        ).astype(np.float32)
        l3 = np.pad(l3_main, (pre_samples, 0)) * float(weights.get("sub", 1.0))

        # Layer 4: Debris (泊松脉冲碎屑层)
        l4_main = np.zeros(main_samples, dtype=np.float32)
        n_debris = int(20 * intensity)
        for _ in range(n_debris):
            pos = int(rng.uniform(0.015, 0.65) * main_samples)
            d_len = min(main_samples - pos, int(rng.uniform(0.006, 0.028) * sample_rate))
            if d_len > 12:
                d_burst = DSPPrimitives.pink_noise(d_len, rng=rng) * np.exp(-np.linspace(0, 6.0, d_len, dtype=np.float32))
                l4_main[pos:pos + d_len] += rng.uniform(0.25, 0.88) * d_burst
        l4_main = 0.58 * DSPPrimitives.biquad_filter(
            l4_main,
            (prof["debris_freq_range"][0], min(sample_rate * 0.45, prof["debris_freq_range"][1])),
            sample_rate,
            btype="band",
        )
        l4 = np.pad(l4_main, (pre_samples, 0)) * float(weights.get("debris", 1.0))

        # Layer 5: Resonance (材质色散双峰模态共振衰减)
        l5_main = 0.68 * DSPPrimitives.modal_resonator_bank(
            main_samples,
            sample_rate,
            modes_hz=prof["modes_hz"],
            mode_gains=prof["mode_gains"],
            decay_s=prof["decay_s"],
            pitch_scale=var["pitch_shift"],
            dispersion_strength=prof["dispersion_strength"],
            beating_hz=prof["beating_hz"],
            rng=rng,
        )
        l5 = np.pad(l5_main, (pre_samples, 0)) * float(weights.get("resonance", 1.0))

        # Layer 6: Cinematic Enhancement (前置反向吸音 Pre-Suction + 冲击波空气排开)
        l6 = np.zeros(num_samples, dtype=np.float32)
        if pre_samples > 32:
            suction_noise = DSPPrimitives.pink_noise(pre_samples, rng=rng)
            suction_filt = DSPPrimitives.biquad_filter(suction_noise, (180.0, 2400.0), sample_rate, btype="band")
            suction_env = np.linspace(0.0, 1.0, pre_samples, dtype=np.float32) ** 2.6
            l6[:pre_samples] = p_cfg.get("pre_suction", 0.3) * suction_filt * suction_env
        shock_whoosh = DSPPrimitives.dynamic_formant_whoosh(
            main_samples, sample_rate, 680.0, 190.0, 65.0, peak_ratio=0.18, q_factor=2.2, rng=rng
        )
        l6[pre_samples:] = p_cfg["cinematic_layer_gain"] * 0.62 * shock_whoosh
        l6 *= float(weights.get("cinematic", 1.0))

        combined = (l1 + l2 + l3 + l4 + l5 + l6) * intensity
        peak = float(np.max(np.abs(combined)))
        if peak > 1e-6:
            combined = combined * (min(0.94, 0.88 * intensity) / peak)
        combined = np.tanh(combined * 1.12).astype(np.float32)

        layers_info = [
            {"layer": "Layer 1: Hertzian Transient", "rms": round(float(np.sqrt(np.mean(l1 ** 2))), 4)},
            {"layer": "Layer 2: Body Impact", "rms": round(float(np.sqrt(np.mean(l2 ** 2))), 4)},
            {"layer": "Layer 3: Sub Impact & Harmonics", "rms": round(float(np.sqrt(np.mean(l3 ** 2))), 4)},
            {"layer": "Layer 4: Material Debris", "rms": round(float(np.sqrt(np.mean(l4 ** 2))), 4)},
            {"layer": "Layer 5: Dispersive Modal Resonance", "rms": round(float(np.sqrt(np.mean(l5 ** 2))), 4)},
            {"layer": "Layer 6: Pre-Suction & Shockwave", "rms": round(float(np.sqrt(np.mean(l6 ** 2))), 4)},
        ]
        return combined, layers_info


class ExplosionEngine:
    """
    5.2 爆炸声音引擎 (v2 Friedlander 冲击波物理升级版)：
    1. Initial Blast (Friedlander 激波方程 $p(t) = p_0 (1 - t/t_+) e^{-b t / t_+}$ + 高频非线性激波撕裂 Air-Crack)
    2. Pressure Wave (超音速球面冲击波过境扫频)
    3. Low Frequency Body ($1/f^2$ 布朗噪声轰鸣主体 + 大地先导地震波 Seismic Pre-Rumble)
    4. Debris (多材質弹片、碎石与建筑物二次坍塌簇)
    5. Environmental Reflection (空间早期强反射轰鸣)
    6. Distant Tail (远场低频大气散射滚雷尾音)
    """

    def synthesize_explosion(
        self,
        scale: str = "large",               # small, medium, large, massive
        explosion_type: str = "chemical",   # chemical, fire, magic, shockwave, structural
        intensity: float = 0.95,
        sample_rate: int = 48000,
        variation_idx: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        scale_dur = {"small": 1.1, "medium": 1.8, "large": 2.6, "massive": 3.8}.get(scale, 2.2)
        var = AudioVariationEngine.get_variation_params(f"explosion_{scale}_{explosion_type}", variation_idx)
        rng = np.random.default_rng(var["rng_seed"])

        dur = scale_dur * var["duration_scale"]
        num_samples = max(1024, int(dur * sample_rate))
        t = np.arange(num_samples, dtype=np.float32) / sample_rate

        # 0. 先导大地低频地震波 (Seismic Ground Pre-Rumble, 前 35ms)
        pre_n = min(num_samples // 8, int(0.035 * sample_rate))
        brown_full = DSPPrimitives.brown_noise(num_samples, rng=rng)

        # 1. Initial Blast: Friedlander 冲击波超压曲线 + 激波高频撕裂 (Shock-Front Air Crack)
        t_plus = 0.008 * math.sqrt(scale_dur)
        t_blast = np.maximum(0.0, t - (pre_n / sample_rate))
        friedlander = (1.0 - t_blast / t_plus) * np.exp(-2.2 * t_blast / t_plus).astype(np.float32)
        friedlander[:pre_n] = 0.0
        crack_len = min(num_samples - pre_n, int(0.028 * sample_rate))
        air_crack = np.zeros(num_samples, dtype=np.float32)
        if crack_len > 16:
            crack_raw = DSPPrimitives.pink_noise(crack_len, rng=rng)
            # 非线性激波硬削波撕裂质感
            air_crack[pre_n:pre_n + crack_len] = np.tanh(crack_raw * 3.2) * np.exp(-np.linspace(0, 5.5, crack_len, dtype=np.float32))
        blast = 0.75 * friedlander + 0.95 * air_crack

        # 2. Pressure Wave (超音速冲击波过境扫频)
        pw_freq = np.exp(np.linspace(math.log(920.0), math.log(36.0), num_samples, dtype=np.float32))
        pw_env = np.exp(-t / (0.28 * scale_dur))
        pressure_wave = 0.85 * pw_env * np.sin(2.0 * math.pi * np.cumsum(pw_freq) / sample_rate).astype(np.float32)

        # 3. Low Frequency Body ($1/f^2$ 布朗轰鸣主体)
        low_body = DSPPrimitives.biquad_filter(brown_full, (22.0, 145.0), sample_rate, btype="band")
        low_body *= np.exp(-t / (0.48 * scale_dur)).astype(np.float32) * 1.45

        # 4. Debris (飞溅碎石、金属弹片与结构二次坍塌)
        debris = np.zeros(num_samples, dtype=np.float32)
        for _ in range(int(30 * scale_dur)):
            pos = int(rng.uniform(0.05, 0.72) * num_samples)
            d_len = min(num_samples - pos, int(rng.uniform(0.01, 0.055) * sample_rate))
            if d_len > 16:
                debris[pos:pos + d_len] += rng.uniform(0.3, 0.95) * DSPPrimitives.pink_noise(d_len, rng=rng) * np.hanning(d_len)
        debris = 0.55 * DSPPrimitives.biquad_filter(debris, (700.0, 8200.0), sample_rate, btype="band")

        # 5 & 6. Environmental Reflection & Distant Rolling Tail (远场滚雷尾音)
        tail_noise = DSPPrimitives.biquad_filter(brown_full, 340.0, sample_rate, btype="low")
        tail_env = (t / max(0.05, 0.16 * scale_dur)) * np.exp(-t / (0.58 * scale_dur))
        distant_tail = 0.75 * tail_noise * tail_env.astype(np.float32)

        magic_shimmer = np.zeros(num_samples, dtype=np.float32)
        if explosion_type in ("magic", "energy"):
            magic_shimmer = 0.48 * DSPPrimitives.modal_resonator_bank(
                num_samples, sample_rate,
                MATERIAL_ACOUSTIC_DB[MaterialType.MAGIC_ENERGY.value]["modes_hz"],
                MATERIAL_ACOUSTIC_DB[MaterialType.MAGIC_ENERGY.value]["mode_gains"],
                decay_s=0.65 * scale_dur,
                pitch_scale=var["pitch_shift"],
                rng=rng,
            )

        # v2.1 升级：Burgers 非线性激波陡化与 Rankine-Hugoniot 弱激波间断
        raw_blast = blast + pressure_wave
        if HAS_MATH_PHYSICS:
            steep_blast = DSPPrimitives.burgers_shock_steepening(
                raw_blast, sample_rate, peak_overpressure_kpa=85.0 * intensity, propagation_distance_m=12.0
            )
        else:
            steep_blast = raw_blast

        sig = (steep_blast + low_body + debris + distant_tail + magic_shimmer) * intensity
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-6:
            sig = sig * (0.94 / peak)
        sig = np.tanh(sig * 1.18).astype(np.float32)
        layers = [
            {"stage": "1. Initial Blast (Friedlander Overpressure & Shock Air-Crack)"},
            {"stage": "2. Supersonic Pressure Wave"},
            {"stage": "3. Low Frequency Brownian Body & Seismic Pre-Rumble"},
            {"stage": "4. Multi-Material Debris & Structural Collapse"},
            {"stage": "5. Environmental Reflection"},
            {"stage": "6. Distant Atmospheric Rolling Tail"},
        ]
        return sig, layers


class EnergySoundEngine:
    """5.3 能量与魔法特效声音引擎：支持蓄力、能量释放、光束与空间次元斩"""

    def synthesize_energy_fx(
        self,
        fx_type: str = ActionType.ENERGY_RELEASE.value,
        duration: float = 0.90,
        intensity: float = 0.85,
        sample_rate: int = 48000,
        variation_idx: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        var = AudioVariationEngine.get_variation_params(f"energy_{fx_type}", variation_idx)
        rng = np.random.default_rng(var["rng_seed"])
        num_samples = max(512, int(duration * var["duration_scale"] * sample_rate))
        t = np.arange(num_samples, dtype=np.float32) / sample_rate

        if fx_type == ActionType.ENERGY_CHARGE.value:
            carrier_f = np.linspace(140.0, 920.0, num_samples, dtype=np.float32) * var["pitch_shift"]
            mod_f = np.linspace(12.0, 85.0, num_samples, dtype=np.float32)
            env = np.linspace(0.05, 1.0, num_samples, dtype=np.float32) ** 1.6
        elif fx_type == ActionType.SPATIAL_SLASH.value:
            carrier_f = np.exp(np.linspace(math.log(2800.0), math.log(65.0), num_samples, dtype=np.float32))
            mod_f = np.linspace(240.0, 28.0, num_samples, dtype=np.float32)
            env = np.exp(-t / (duration * 0.45)).astype(np.float32)
        else:
            carrier_f = np.linspace(640.0, 180.0, num_samples, dtype=np.float32) * var["pitch_shift"]
            mod_f = np.linspace(95.0, 22.0, num_samples, dtype=np.float32)
            env = np.exp(-t / (duration * 0.5)).astype(np.float32)

        mod_phase = np.cumsum(2.0 * math.pi * mod_f / sample_rate)
        car_phase = np.cumsum(2.0 * math.pi * carrier_f / sample_rate)
        fm_sig = np.sin(car_phase + 2.8 * np.sin(mod_phase)).astype(np.float32)
        shimmer = DSPPrimitives.modal_resonator_bank(
            num_samples, sample_rate, [528.0, 1056.0, 2112.0, 4224.0], [0.5, 0.4, 0.3, 0.2],
            decay_s=duration * 0.7, pitch_scale=var["pitch_shift"], rng=rng
        )
        sig = (0.72 * fm_sig * env + 0.38 * shimmer) * intensity
        peak = float(np.max(np.abs(sig)))
        if peak > 1e-6:
            sig = sig * (0.88 / peak)
        return sig.astype(np.float32), [{"layer": "FM Plasma Core", "fx_type": fx_type}, {"layer": "Harmonic Shimmer"}]


# ============================================================================
# 6.5 声源电平分级与频谱细节整形 (v2.2 Source Level Classes & HF Detail)
# ============================================================================

# 各类声源的电影混音参考电平（短时峰值响度 dBFS，单声道干声、1 米参考距离）、
# 高频细节目标（>2kHz 能量占比）、距离衰减指数与音画同步锚点。
# anchor: "transient" = 对齐攻击沿（碰撞/脚步/爆炸）；"peak" = 对齐能量最强处（破风、蓄力、衣料等渐强声）
SOURCE_CATEGORY_PROFILES: Dict[str, Dict[str, Any]] = {
    "explosion":     {"level_db": -6.0,  "hf_target": 0.10, "hf_band": (2000.0, 12000.0), "release_ms": 140.0, "rolloff": 0.40, "anchor": "transient"},
    "heavy_impact":  {"level_db": -9.0,  "hf_target": 0.12, "hf_band": (1800.0, 10000.0), "release_ms": 45.0,  "rolloff": 0.65, "anchor": "transient"},
    "metal_contact": {"level_db": -11.0, "hf_target": 0.32, "hf_band": (3500.0, 15000.0), "release_ms": 70.0,  "rolloff": 0.78, "anchor": "transient"},
    "body_hit":      {"level_db": -13.0, "hf_target": 0.12, "hf_band": (1500.0, 7500.0),  "release_ms": 22.0,  "rolloff": 0.78, "anchor": "transient"},
    "energy":        {"level_db": -12.0, "hf_target": 0.10, "hf_band": (3000.0, 14000.0), "release_ms": 60.0,  "rolloff": 0.70, "anchor": "transient"},
    "energy_swell":  {"level_db": -13.0, "hf_target": 0.10, "hf_band": (3000.0, 14000.0), "release_ms": 60.0,  "rolloff": 0.70, "anchor": "peak"},
    "projectile":    {"level_db": -15.0, "hf_target": 0.18, "hf_band": (2500.0, 12000.0), "release_ms": 35.0,  "rolloff": 0.78, "anchor": "transient"},
    "whoosh":        {"level_db": -18.0, "hf_target": 0.14, "hf_band": (2500.0, 11000.0), "release_ms": 45.0,  "rolloff": 0.78, "anchor": "peak"},
    "handling":      {"level_db": -19.0, "hf_target": 0.22, "hf_band": (3000.0, 12000.0), "release_ms": 40.0,  "rolloff": 0.78, "anchor": "peak"},
    "footstep":      {"level_db": -20.0, "hf_target": 0.12, "hf_band": (2000.0, 9000.0),  "release_ms": 20.0,  "rolloff": 0.78, "anchor": "transient"},
    "cloth":         {"level_db": -25.0, "hf_target": 0.0,  "hf_band": (3000.0, 10000.0), "release_ms": 40.0,  "rolloff": 0.78, "anchor": "peak"},
}

EVENT_SOURCE_CATEGORY: Dict[str, str] = {
    ActionType.WEAPON_CLASH.value: "metal_contact",
    ActionType.PARRY.value: "metal_contact",
    ActionType.WEAPON_DROP.value: "metal_contact",
    "cinematic_impact": "heavy_impact",
    ActionType.PUNCH.value: "body_hit",
    ActionType.KICK.value: "body_hit",
    ActionType.BODY_IMPACT.value: "body_hit",
    ActionType.LAND.value: "body_hit",
    ActionType.OBJECT_FALL.value: "body_hit",
    ActionType.ARROW_RELEASE.value: "projectile",
    ActionType.SWING.value: "whoosh",
    ActionType.SLASH.value: "whoosh",
    ActionType.HEAVY_CHOP.value: "whoosh",
    ActionType.THRUST.value: "whoosh",
    ActionType.WEAPON_SPIN.value: "whoosh",
    ActionType.THROW_OBJECT.value: "whoosh",
    ActionType.DRAW_WEAPON.value: "handling",
    ActionType.SHEATHE_WEAPON.value: "handling",
    ActionType.BOW_DRAW.value: "handling",
    ActionType.WALK.value: "footstep",
    ActionType.RUN.value: "footstep",
    ActionType.SPRINT.value: "footstep",
    ActionType.JUMP.value: "footstep",
    "cloth_rustle": "cloth",
    "cloth": "cloth",
    ActionType.ROLL.value: "cloth",
    ActionType.DODGE.value: "cloth",
    ActionType.ENERGY_RELEASE.value: "energy",
    ActionType.ENERGY_CHARGE.value: "energy_swell",
    ActionType.ENERGY_BEAM.value: "energy_swell",
    ActionType.SPATIAL_SLASH.value: "energy_swell",
}

# 地面硬度对脚步高频细节的缩放
_GROUND_BRIGHTNESS: Dict[str, float] = {
    GroundMaterial.STONE_SLAB.value: 1.0, GroundMaterial.TILE.value: 1.05, GroundMaterial.METAL_FLOOR.value: 1.15,
    GroundMaterial.WOOD_FLOOR.value: 0.85, GroundMaterial.GRAVEL.value: 1.1, GroundMaterial.WATER.value: 1.0,
    GroundMaterial.SNOW.value: 0.7, GroundMaterial.GRASS.value: 0.6, GroundMaterial.SAND.value: 0.65, GroundMaterial.MUD.value: 0.45,
}


def get_source_category(event_type: str) -> str:
    if event_type in EVENT_SOURCE_CATEGORY:
        return EVENT_SOURCE_CATEGORY[event_type]
    if str(event_type).startswith(("explosion", "shockwave")):
        return "explosion"
    return "heavy_impact"


class SourceShaping:
    """
    声源整形（在空间化之前对单声道干声执行）：
    1. 25Hz 次声/直流隔离：避免不可闻的次声能量主导峰值归一化（爆炸声过小的根因）
    2. 包络跟随高频细节层：按声源类别补足 >2kHz 的空气感/金属亮度/皮肉脆响（整体发闷的根因）
    3. 类别参考电平：用短时峰值响度把各类声源放到电影混音的相对层级（爆炸 > 重击 > 金属交击 > 拳脚 > 破风 > 脚步 > 衣料）
    """

    HF_SPLIT_HZ = 2000.0

    @staticmethod
    def short_term_peak_db(x: np.ndarray, sample_rate: int, window_s: float = 0.05) -> float:
        if len(x) == 0:
            return -120.0
        win = max(8, min(len(x), int(window_s * sample_rate)))
        csum = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
        ms = (csum[win:] - csum[:-win]) / win
        return 10.0 * math.log10(max(1e-14, float(np.max(ms))))

    @staticmethod
    def _band_noise(n: int, sample_rate: int, band: Tuple[float, float], rng: np.random.Generator) -> np.ndarray:
        spec = np.fft.rfft(rng.standard_normal(n))
        freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
        lo, hi = band
        edge_lo, edge_hi = 0.35 * lo, 0.25 * hi
        mask = np.clip((freqs - (lo - edge_lo)) / max(1.0, edge_lo), 0.0, 1.0) * np.clip(((hi + edge_hi) - freqs) / max(1.0, edge_hi), 0.0, 1.0)
        mask = 0.5 - 0.5 * np.cos(math.pi * mask)  # 升余弦过渡带
        tilt = 1.0 / np.sqrt(np.maximum(freqs, lo) / lo)  # 带内 1/f 粉红倾斜，避免嘶声刺耳
        return np.fft.irfft(spec * mask * tilt, n=n).astype(np.float32)

    @staticmethod
    def _envelope(x: np.ndarray, sample_rate: int, release_ms: float) -> np.ndarray:
        """瞬时起音、指数释放的包络跟随（FFT 因果卷积，无 Python 循环）"""
        n = len(x)
        k_len = max(8, min(n, int(5.0 * release_ms * 0.001 * sample_rate)))
        kernel = np.exp(-np.arange(k_len) / max(1.0, release_ms * 0.001 * sample_rate))
        n_fft = 1 << (n + k_len - 1).bit_length()
        env = np.fft.irfft(np.fft.rfft(np.abs(x), n_fft) * np.fft.rfft(kernel, n_fft), n_fft)[:n]
        env = np.maximum(env, 0.0) / float(np.sum(kernel))
        return env.astype(np.float32)

    @classmethod
    def add_hf_detail(
        cls,
        x: np.ndarray,
        sample_rate: int,
        target_ratio: float,
        band: Tuple[float, float],
        release_ms: float,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, float, float]:
        """把 >2kHz 能量占比补到 target_ratio（已足够亮则不处理）；返回 (信号, 处理前占比, 处理后占比)"""
        n = len(x)
        if n < 256:
            return x, 0.0, 0.0
        freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
        hf_mask = freqs >= cls.HF_SPLIT_HZ
        p_x = np.abs(np.fft.rfft(x)) ** 2
        e_tot, e_hf = float(p_x.sum()), float(p_x[hf_mask].sum())
        before = e_hf / max(1e-20, e_tot)
        if target_ratio <= 0.0 or before >= target_ratio or e_tot <= 0.0:
            return x, before, before

        noise = cls._band_noise(n, sample_rate, band, rng) * cls._envelope(x, sample_rate, release_ms)
        p_n = np.abs(np.fft.rfft(noise)) ** 2
        e_n, e_nh = float(p_n.sum()), float(p_n[hf_mask].sum())
        denom = e_nh - target_ratio * e_n
        numer = target_ratio * e_tot - e_hf
        if denom <= 1e-20 or numer <= 0.0:
            return x, before, before
        g = math.sqrt(numer / denom)
        g = min(g, math.sqrt(e_tot / max(1e-20, e_n)))  # 细节层能量不超过原信号
        out = (x + g * noise).astype(np.float32)
        after = (e_hf + g * g * e_nh) / max(1e-20, e_tot + g * g * e_n)
        return out, before, after

    @classmethod
    def shape(
        cls,
        mono: np.ndarray,
        event_type: str,
        sample_rate: int,
        intensity: float = 0.85,
        material: Optional[str] = None,
        variation_idx: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        category = get_source_category(event_type)
        prof = SOURCE_CATEGORY_PROFILES[category]
        x = np.nan_to_num(mono.astype(np.float32))

        # 1) 次声 / 直流隔离
        x = DSPPrimitives.biquad_filter(x - float(np.mean(x)), 25.0, sample_rate, btype="high")

        # 2) 高频细节（金属类按材质亮度、脚步按地面硬度缩放）
        target = float(prof["hf_target"])
        if material:
            mat_key = str(material).split("_vs_")[0].split("_on_")[0]
            if category in ("metal_contact", "heavy_impact", "projectile") and mat_key in MATERIAL_ACOUSTIC_DB:
                target *= float(np.clip(MATERIAL_ACOUSTIC_DB[mat_key]["brightness"] / 0.9, 0.35, 1.1))
            elif category == "footstep":
                target *= _GROUND_BRIGHTNESS.get(mat_key, 1.0)
        seed = int.from_bytes(hashlib.md5(f"hf:{event_type}:{variation_idx}".encode("utf-8")).digest()[:4], "little")
        x, hf_before, hf_after = cls.add_hf_detail(
            x, sample_rate, target, prof["hf_band"], prof["release_ms"], np.random.default_rng(seed)
        )

        # 3) 类别参考电平（力度只做 ±几 dB 的微调，不改变类别层级）
        level_target = float(prof["level_db"]) + 12.0 * math.log10(float(np.clip(intensity, 0.05, 1.0)) / 0.85)
        measured = cls.short_term_peak_db(x, sample_rate)
        if measured > -100.0:
            x = x * (10.0 ** ((level_target - measured) / 20.0))
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 0.98:
            x = (0.98 * np.tanh(x / 0.98)).astype(np.float32)

        return x.astype(np.float32), {
            "source_category": category,
            "source_level_db": round(level_target, 1),
            "hf_ratio_before": round(hf_before, 3),
            "hf_ratio_after": round(hf_after, 3),
            "distance_rolloff": prof["rolloff"],
            "sync_anchor": prof["anchor"],
        }


# ============================================================================
# 7. 三维空间声音与双耳 HRTF 声学传播系统 (v2 Upgraded Section 7)
# ============================================================================

class DistanceAudioModel:
    """7.2 距离声学模型：基于物理距离计算空气高频吸收、近场邻近效应、远场直达声衰减与物理传播声速延迟"""

    def apply_distance_model(
        self,
        mono_signal: np.ndarray,
        distance_m: float,
        sample_rate: int = 48000,
        rolloff: float = 0.78,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        dist = max(0.3, float(distance_m))
        # rolloff 按声源类别区分：爆炸等巨响声源的电影混音衰减远缓于物理 1/r（距离感主要靠滤波与混响表达）
        direct_gain = float(np.clip((1.5 / max(1.0, dist)) ** float(rolloff), 0.06, 1.25))

        # ISO 9613 大气高频吸收低通滤波（大气吸收只削高频，低频传得最远）
        cutoff_hz = float(np.clip(18500.0 * math.exp(-0.048 * max(0.0, dist - 1.2)), 950.0, sample_rate * 0.46))
        filtered = DSPPrimitives.biquad_filter(mono_signal, cutoff_hz, sample_rate, btype="low")

        # 近场低频邻近效应 (Proximity Effect)。
        # 注：旧版在 >8m 时做 55Hz 高通，与物理相反（远处爆炸恰恰只剩低频轰鸣），已移除。
        if dist < 2.0:
            low_prox = DSPPrimitives.biquad_filter(mono_signal, 160.0, sample_rate, btype="low")
            filtered = filtered + 0.25 * (2.0 - dist) * low_prox

        wet_ratio_boost = float(np.clip(0.10 + 0.032 * dist, 0.10, 0.72))
        propagation_delay_ms = round((max(0.0, dist - 1.5) / SPEED_OF_SOUND) * 1000.0, 2)
        return (filtered * direct_gain).astype(np.float32), {
            "distance_m": round(dist, 2),
            "direct_gain": round(direct_gain, 3),
            "air_absorption_cutoff_hz": round(cutoff_hz, 1),
            "distance_wet_boost": round(wet_ratio_boost, 3),
            "physical_propagation_delay_ms": propagation_delay_ms,
        }


class DopplerEngine:
    """7.4 多普勒效应引擎：根据声源相对摄像机径向速度或轨迹计算连续频率偏移"""

    def apply_doppler(
        self,
        mono_signal: np.ndarray,
        radial_velocity_ms: float = 0.0,
        trajectory: Optional[List[Dict[str, float]]] = None,
        sample_rate: int = 48000,
    ) -> np.ndarray:
        n = len(mono_signal)
        if n < 32:
            return mono_signal

        if trajectory and len(trajectory) >= 2:
            d_start = SpatialPosition(**{k: trajectory[0].get(k, 0.0) for k in ("x", "y", "z")}).distance
            d_end = SpatialPosition(**{k: trajectory[-1].get(k, 0.0) for k in ("x", "y", "z")}).distance
            dur = n / sample_rate
            v_avg = (d_start - d_end) / max(0.05, dur)
            v_curve = np.linspace(v_avg * 1.2, -v_avg * 0.8, n, dtype=np.float32)
        else:
            v_curve = np.full(n, float(radial_velocity_ms), dtype=np.float32)

        v_clamped = np.clip(v_curve, -85.0, 85.0)
        if float(np.max(np.abs(v_clamped))) < 0.8:
            return mono_signal

        doppler_ratio = SPEED_OF_SOUND / (SPEED_OF_SOUND - v_clamped)
        read_indices = np.cumsum(doppler_ratio)
        read_indices = read_indices * ((n - 1) / max(1.0, float(read_indices[-1])))
        src_indices = np.arange(n, dtype=np.float32)
        return np.interp(read_indices, src_indices, mono_signal).astype(np.float32)


class OcclusionEngine:
    """7.5 声音遮挡模拟引擎：当声源位于墙后或障碍物后时，衰减高频直达声并提升绕射比例"""

    def apply_occlusion(
        self,
        mono_signal: np.ndarray,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        sample_rate: int = 48000,
    ) -> Tuple[np.ndarray, float]:
        occ = float(np.clip(occlusion_factor if occluded else 0.0, 0.0, 0.95))
        if occ <= 0.02:
            return mono_signal, 0.0
        # v2.1 升级：Biot-Tolstoy-Medwin (BTM) 棱边解析时域绕射卷积
        cutoff_hz = float(np.clip(8500.0 * ((1.0 - occ) ** 1.8), 320.0, 8500.0))
        muffled = DSPPrimitives.biquad_filter(mono_signal, cutoff_hz, sample_rate, btype="low")
        direct_scale = 1.0 - 0.58 * occ

        if HAS_MATH_PHYSICS and occ > 0.15 and len(mono_signal) > 64:
            btm_ir = SpatialAcousticDiffractionHOA.compute_btm_edge_diffraction_ir(
                sample_rate=sample_rate, dist_source_edge_m=1.8, dist_edge_receiver_m=2.2, ir_length_samples=128
            )
            if HAS_SCIPY:
                diffracted = sp_signal.fftconvolve(mono_signal, btm_ir, mode="same").astype(np.float32)
            else:
                diffracted = np.convolve(mono_signal, btm_ir, mode="same")[:len(mono_signal)].astype(np.float32)
            out = (1.0 - occ) * muffled * direct_scale + occ * diffracted
            return out.astype(np.float32), occ

        return (muffled * direct_scale).astype(np.float32), occ


class EnvironmentReverb:
    """
    7.3 环境混响引擎 (v2 升级版)：
    结合早期空间几何墙面反射抽头 (Early Reflections) + 立体声解相关丝绒扩散核 (Decorrelated Velvet/Exponential Diffuse Tail)，
    支持从 0.3s 小房间到 3.1s 地下洞穴/峡谷的平滑真实混响尾音，消除有限梳状滤波器的金属颤音。
    """

    def apply_reverb(
        self,
        stereo_dry: np.ndarray,
        environment_type: str = EnvironmentType.CASTLE.value,
        distance_wet_boost: float = 0.15,
        occlusion_factor: float = 0.0,
        reverb_scale: float = 1.0,
        sample_rate: int = 48000,
        custom_ir_wav: Optional[str] = None,
    ) -> np.ndarray:
        if custom_ir_wav and os.path.isfile(custom_ir_wav):
            ir_stereo, _ = AudioIO.read_wav(custom_ir_wav, target_sr=sample_rate)
            ir_len = min(len(ir_stereo), int(3.0 * sample_rate))
            ir_L, ir_R = ir_stereo[:ir_len, 0], ir_stereo[:ir_len, 1]
            norm = math.sqrt(float(np.sum(ir_L ** 2) + np.sum(ir_R ** 2)) * 0.5 + 1e-8)
            ir_L, ir_R = (ir_L / norm) * 0.55, (ir_R / norm) * 0.55
            n_in, n_total = stereo_dry.shape[0], stereo_dry.shape[0] + ir_len
            n_fft = 1 << (n_total - 1).bit_length()
            wet_L = np.fft.irfft(np.fft.rfft(stereo_dry[:, 0], n_fft) * np.fft.rfft(ir_L, n_fft), n_fft)[:n_total].astype(np.float32)
            wet_R = np.fft.irfft(np.fft.rfft(stereo_dry[:, 1], n_fft) * np.fft.rfft(ir_R, n_fft), n_fft)[:n_total].astype(np.float32)
            padded = np.zeros((n_total, 2), dtype=np.float32)
            padded[:n_in] = stereo_dry
            wet_mix = float(np.clip((0.25 + 0.40 * distance_wet_boost + 0.18 * occlusion_factor) * reverb_scale, 0.05, 0.68))
            dry_mix = 1.0 - 0.30 * wet_mix
            return np.stack([dry_mix * padded[:, 0] + wet_mix * wet_L, dry_mix * padded[:, 1] + wet_mix * wet_R], axis=-1).astype(np.float32)
        cfg = ENVIRONMENT_REVERB_DB.get(environment_type, ENVIRONMENT_REVERB_DB[EnvironmentType.CASTLE.value])
        rt60 = max(0.15, cfg["rt60_s"] * reverb_scale)
        pre_delay_samples = max(1, int(cfg["pre_delay_ms"] * 0.001 * sample_rate))
        wet_mix = float(np.clip((cfg["base_wet"] + 0.45 * distance_wet_boost + 0.20 * occlusion_factor) * reverb_scale, 0.05, 0.72))

        tail_samples = min(int(1.6 * sample_rate), int(rt60 * 0.52 * sample_rate))
        n_in = stereo_dry.shape[0]
        n_total = n_in + tail_samples
        padded = np.zeros((n_total, 2), dtype=np.float32)
        padded[:n_in, :] = stereo_dry

        mono_src = 0.5 * (padded[:, 0] + padded[:, 1])

        # 1) Early Reflections (早期空间墙面几何反射抽头)
        early_L = np.zeros(n_total, dtype=np.float32)
        early_R = np.zeros(n_total, dtype=np.float32)
        early_taps_ms = [
            (7.9, 0.46, -0.35), (13.4, 0.38, 0.42), (21.2, 0.31, -0.52),
            (31.8, 0.25, 0.48), (43.5, 0.19, -0.28), (58.9, 0.14, 0.30),
        ]
        for delay_ms, tap_gain, pan in early_taps_ms:
            d_samp = pre_delay_samples + int(delay_ms * 0.001 * sample_rate)
            if d_samp < n_total:
                early_L[d_samp:] += tap_gain * (0.5 * (1.0 - pan)) * mono_src[:-d_samp]
                early_R[d_samp:] += tap_gain * (0.5 * (1.0 + pan)) * mono_src[:-d_samp]

        # 2) Late Decorrelated Diffuse Tail (FFT 快速卷积解相关扩散冲击响应核)
        ir_len = max(256, tail_samples)
        t_ir = np.arange(ir_len, dtype=np.float32) / sample_rate
        rt_low = max(0.15, rt60)
        rt_high = max(0.08, rt60 * 0.35)
        low_env = np.exp(-6.9078 * t_ir / rt_low).astype(np.float32)
        high_env = np.exp(-6.9078 * t_ir / rt_high).astype(np.float32)
        rng_ir = np.random.default_rng(
            int.from_bytes(hashlib.md5(str(environment_type).encode("utf-8")).digest()[:4], "little") % 100000
        )
        nL = rng_ir.standard_normal(ir_len).astype(np.float32)
        nR = rng_ir.standard_normal(ir_len).astype(np.float32)
        ir_L = DSPPrimitives.biquad_filter(nL * low_env, 1200.0, sample_rate, "low") + 0.45 * DSPPrimitives.biquad_filter(nL * high_env, 1200.0, sample_rate, "high")
        ir_R = DSPPrimitives.biquad_filter(nR * low_env, 1200.0, sample_rate, "low") + 0.45 * DSPPrimitives.biquad_filter(nR * high_env, 1200.0, sample_rate, "high")
        if pre_delay_samples < ir_len:
            ir_L = np.roll(ir_L, pre_delay_samples)
            ir_R = np.roll(ir_R, pre_delay_samples)
            ir_L[:pre_delay_samples] = 0.0
            ir_R[:pre_delay_samples] = 0.0

        # 归一化扩散核能量
        ir_norm = math.sqrt(float(np.sum(ir_L ** 2)) + 1e-6)
        ir_L = (ir_L / ir_norm) * 0.55
        ir_R = (ir_R / ir_norm) * 0.55

        n_fft = 1 << (n_total + ir_len - 1).bit_length()
        src_spec = np.fft.rfft(mono_src, n=n_fft)
        late_L = np.fft.irfft(src_spec * np.fft.rfft(ir_L, n=n_fft), n=n_fft)[:n_total].astype(np.float32)
        late_R = np.fft.irfft(src_spec * np.fft.rfft(ir_R, n=n_fft), n=n_fft)[:n_total].astype(np.float32)

        damp_cutoff = max(1400.0, 11000.0 * (1.0 - 0.72 * cfg["damping"]))
        wet_L = DSPPrimitives.biquad_filter(cfg["early_gain"] * early_L + late_L, damp_cutoff, sample_rate, btype="low")
        wet_R = DSPPrimitives.biquad_filter(cfg["early_gain"] * early_R + late_R, damp_cutoff, sample_rate, btype="low")

        out = np.zeros((n_total, 2), dtype=np.float32)
        dry_mix = 1.0 - 0.35 * wet_mix
        out[:, 0] = dry_mix * padded[:, 0] + wet_mix * wet_L
        out[:, 1] = dry_mix * padded[:, 1] + wet_mix * wet_R
        return out


class SpatialSoundCore:
    """
    7.1 三维空间声音核心 (v2 双耳 HRTF 升级版)：
    - 整合轨迹动态声像定位 (Equal-Power Panning)
    - 亚采样分数延迟线双耳时间差 (Fractional-Delay ITD)
    - 频率相关双耳头部阴影效应 (Head-Shadowing High-Shelf Filter：远耳高频额外衰减高达 -7.5dB)
    - 距离大气吸收、多普勒频移、障碍物遮挡与解相关扩散混响
    """

    def __init__(self) -> None:
        self.distance_model = DistanceAudioModel()
        self.doppler_engine = DopplerEngine()
        self.occlusion_engine = OcclusionEngine()
        self.reverb_engine = EnvironmentReverb()

    def process_spatial_audio(
        self,
        mono_signal: np.ndarray,
        spatial_pos: Dict[str, float],
        direction: str = "center",
        trajectory: Optional[List[Dict[str, float]]] = None,
        radial_velocity_ms: float = 0.0,
        environment_type: str = EnvironmentType.CASTLE.value,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        reverb_scale: float = 1.0,
        sample_rate: int = 48000,
        distance_rolloff: float = 0.78,
        custom_ir_wav: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        pos = SpatialPosition(
            x=float(spatial_pos.get("x", 0.0)),
            y=float(spatial_pos.get("y", 0.0)),
            z=float(spatial_pos.get("z", 2.5)),
        )

        # 1) 多普勒频移
        sig_doppler = self.doppler_engine.apply_doppler(mono_signal, radial_velocity_ms, trajectory, sample_rate)

        # 2) 遮挡模拟
        sig_occ, occ_applied = self.occlusion_engine.apply_occlusion(sig_doppler, occluded, occlusion_factor, sample_rate)

        # 3) 远近距离声学模型
        sig_dist, dist_meta = self.distance_model.apply_distance_model(
            sig_occ, pos.distance, sample_rate, rolloff=distance_rolloff
        )

        # 4) 动态轨迹或静态方位声像定位 + 分数延迟线 ITD + 头部高频阴影
        n = len(sig_dist)
        if direction == "left_to_right":
            pan_curve = np.linspace(-0.75, 0.75, n, dtype=np.float32)
        elif direction == "right_to_left":
            pan_curve = np.linspace(0.75, -0.75, n, dtype=np.float32)
        elif trajectory and len(trajectory) >= 2:
            x0 = float(trajectory[0].get("x", pos.x))
            x1 = float(trajectory[-1].get("x", pos.x))
            z_avg = max(0.5, abs(pos.z))
            pan_curve = np.clip(np.linspace(x0 / z_avg, x1 / z_avg, n, dtype=np.float32), -0.92, 0.92)
        else:
            pan_val = float(np.clip(math.sin(math.radians(pos.azimuth_deg)), -0.92, 0.92))
            pan_curve = np.full(n, pan_val, dtype=np.float32)

        angle = (pan_curve + 1.0) * (0.25 * math.pi)
        gain_L = np.cos(angle).astype(np.float32)
        gain_R = np.sin(angle).astype(np.float32)

        mean_pan = float(np.mean(pan_curve))
        # 分数采样点双耳时间差 (Woodworth 球形头模公式最大约 0.65ms)
        itd_fractional_samples = abs(mean_pan) * 0.00064 * sample_rate
        left_ch = sig_dist * gain_L
        right_ch = sig_dist * gain_R

        if itd_fractional_samples > 0.1 and n > 8:
            src_idx = np.arange(n, dtype=np.float32)
            delayed = np.interp(np.maximum(0.0, src_idx - itd_fractional_samples), src_idx, sig_dist).astype(np.float32)
            # 对背侧耳施加头颅高频遮蔽滤波 (Head Shadowing above 1.8kHz)
            shadow_db = -7.5 * abs(mean_pan)
            shadowed = DSPPrimitives.high_shelf_filter(delayed, 1800.0, shadow_db, sample_rate)
            if mean_pan > 0.05:   # 声源在右，左耳为远耳
                left_ch = shadowed * gain_L
            elif mean_pan < -0.05:  # 声源在左，右耳为远耳
                right_ch = shadowed * gain_R

        stereo_dry = np.stack([left_ch, right_ch], axis=-1)

        # 5) 空间混响
        stereo_wet = self.reverb_engine.apply_reverb(
            stereo_dry,
            environment_type=environment_type,
            distance_wet_boost=dist_meta["distance_wet_boost"],
            occlusion_factor=occ_applied,
            reverb_scale=reverb_scale,
            sample_rate=sample_rate,
            custom_ir_wav=custom_ir_wav,
        )

        spatial_meta = {
            **dist_meta,
            "azimuth_deg": round(pos.azimuth_deg, 1),
            "elevation_deg": round(pos.elevation_deg, 1),
            "mean_pan": round(mean_pan, 3),
            "itd_samples": round(itd_fractional_samples, 2),
            "head_shadow_db": round(-7.5 * abs(mean_pan), 2),
            "environment_type": environment_type,
            "occlusion_applied": round(occ_applied, 2),
        }
        return stereo_wet, spatial_meta



    def process_spatial_stereo(
        self,
        stereo_signal: np.ndarray,
        spatial_pos: Dict[str, float],
        direction: str = "center",
        radial_velocity_ms: float = 0.0,
        environment_type: str = EnvironmentType.CASTLE.value,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        reverb_scale: float = 1.0,
        sample_rate: int = 48000,
        distance_rolloff: float = 0.62,
        custom_ir_wav: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """专为真实立体声 WAV 采样与 AI 干声设计的 3D 空间化（保留原始立体声宽度，不强行塌缩为单声道）"""
        pos = SpatialPosition(
            x=float(spatial_pos.get("x", 0.0)),
            y=float(spatial_pos.get("y", 0.0)),
            z=float(spatial_pos.get("z", 2.0)),
        )
        sig = stereo_signal.astype(np.float32)
        if sig.ndim == 1:
            sig = np.stack([sig, sig], axis=-1)
        n = len(sig)

        if abs(radial_velocity_ms) >= 0.8 and n >= 32:
            sig = np.stack([
                self.doppler_engine.apply_doppler(sig[:, 0], radial_velocity_ms, None, sample_rate),
                self.doppler_engine.apply_doppler(sig[:, 1], radial_velocity_ms, None, sample_rate),
            ], axis=-1)

        occ_applied = 0.0
        if occluded and occlusion_factor > 0.02:
            sL, occ_applied = self.occlusion_engine.apply_occlusion(sig[:, 0], True, occlusion_factor, sample_rate)
            sR, _ = self.occlusion_engine.apply_occlusion(sig[:, 1], True, occlusion_factor, sample_rate)
            sig = np.stack([sL, sR], axis=-1)

        sL, dist_meta = self.distance_model.apply_distance_model(sig[:, 0], pos.distance, sample_rate, rolloff=distance_rolloff)
        sR, _ = self.distance_model.apply_distance_model(sig[:, 1], pos.distance, sample_rate, rolloff=distance_rolloff)

        if direction == "left_to_right":
            pan_curve = np.linspace(-0.72, 0.72, n, dtype=np.float32)
        elif direction == "right_to_left":
            pan_curve = np.linspace(0.72, -0.72, n, dtype=np.float32)
        else:
            pan_curve = np.full(n, float(np.clip(math.sin(math.radians(pos.azimuth_deg)), -0.90, 0.90)), dtype=np.float32)

        angle = (pan_curve + 1.0) * (0.25 * math.pi)
        left_ch = sL * (np.cos(angle) * math.sqrt(2.0)).astype(np.float32)
        right_ch = sR * (np.sin(angle) * math.sqrt(2.0)).astype(np.float32)

        mean_pan = float(np.mean(pan_curve))
        itd_samples = abs(mean_pan) * 0.00064 * sample_rate
        if itd_samples > 0.1 and n > 8:
            src_idx = np.arange(n, dtype=np.float32)
            shadow_db = -7.0 * abs(mean_pan)
            if mean_pan > 0.05:
                delayed = np.interp(np.maximum(0.0, src_idx - itd_samples), src_idx, left_ch).astype(np.float32)
                left_ch = DSPPrimitives.high_shelf_filter(delayed, 1800.0, shadow_db, sample_rate)
            elif mean_pan < -0.05:
                delayed = np.interp(np.maximum(0.0, src_idx - itd_samples), src_idx, right_ch).astype(np.float32)
                right_ch = DSPPrimitives.high_shelf_filter(delayed, 1800.0, shadow_db, sample_rate)

        stereo_dry = np.stack([left_ch, right_ch], axis=-1)
        stereo_wet = self.reverb_engine.apply_reverb(
            stereo_dry,
            environment_type=environment_type,
            distance_wet_boost=dist_meta["distance_wet_boost"],
            occlusion_factor=occ_applied,
            reverb_scale=reverb_scale,
            sample_rate=sample_rate,
            custom_ir_wav=custom_ir_wav,
        )
        return stereo_wet, {
            **dist_meta,
            "azimuth_deg": round(pos.azimuth_deg, 1),
            "mean_pan": round(mean_pan, 3),
            "itd_samples": round(itd_samples, 2),
            "environment_type": environment_type,
            "custom_ir_used": bool(custom_ir_wav),
        }


# ============================================================================
# 8. 音画智能同步、7频段防掩蔽与 ITU-R BS.1770-4 响度混音 (v2 Upgraded Sections 6, 8, 9)
# ============================================================================

class FrameAccurateSync:
    """6.1 ~ 6.3 帧级精准音画同步与瞬态峰值对齐修正"""

    SUPPORTED_FPS = (24.0, 25.0, 30.0, 50.0, 60.0, 120.0)

    @staticmethod
    def find_transient_peak_offset_s(audio: np.ndarray, sample_rate: int = 48000, search_window_s: float = 0.12) -> float:
        if len(audio) == 0:
            return 0.0
        mono = np.mean(np.abs(audio), axis=-1) if audio.ndim == 2 else np.abs(audio)
        win = min(len(mono), int(search_window_s * sample_rate))
        if win < 16:
            return 0.0
        smooth_k = max(4, int(0.004 * sample_rate))
        kernel = np.ones(smooth_k, dtype=np.float32) / smooth_k
        env = np.convolve(mono[:win], kernel, mode="same")
        peak_idx = int(np.argmax(env))
        return peak_idx / sample_rate

    @staticmethod
    def find_anchor_offset_s(audio: np.ndarray, sample_rate: int = 48000, anchor: str = "transient") -> float:
        """
        计算声音内部"对齐点"相对缓冲开头的偏移：
        - transient：攻击沿 —— 1ms 平滑包络首次达到全局最大值 50% 的位置（碰撞、脚步、爆炸）
        - peak：能量最强处 —— 10ms 平滑包络的全局最大值（破风、蓄力、衣料等渐强声，画面时间点即动作最猛的瞬间）
        - none：不补偿（环境声）
        旧版只在前 120ms 内找最大值：渐强声的峰值在窗口外，结果被钉在窗口边缘（任意的 ~118ms）。
        """
        if anchor == "none" or len(audio) == 0:
            return 0.0
        mono = np.mean(np.abs(audio), axis=-1) if audio.ndim == 2 else np.abs(audio)
        smooth_s = 0.010 if anchor == "peak" else 0.001
        k = max(2, int(smooth_s * sample_rate))
        env = np.convolve(mono, np.ones(k, dtype=np.float32) / k, mode="same")
        peak_val = float(np.max(env))
        if peak_val <= 1e-9:
            return 0.0
        if anchor == "peak":
            return int(np.argmax(env)) / sample_rate
        return int(np.argmax(env >= 0.5 * peak_val)) / sample_rate

    @classmethod
    def compute_sample_accurate_start(
        cls,
        sync_timestamp_s: float,
        audio: np.ndarray,
        sample_rate: int = 48000,
        align_transient_peak: bool = True,
        physical_delay_ms: float = 0.0,
        anchor: str = "transient",
    ) -> Tuple[int, float]:
        offset_s = cls.find_anchor_offset_s(audio, sample_rate, anchor if align_transient_peak else "none")
        compensated_start_s = max(0.0, sync_timestamp_s - offset_s + physical_delay_ms * 0.001)
        start_sample = int(round(compensated_start_s * sample_rate))
        return start_sample, round(offset_s * 1000.0, 2)


class FrequencyManagement:
    """9.2 7 频段智能频谱分析与冲突检测（Sub Bass / Bass / Low Mid / Mid / High Mid / High / Air）"""

    BANDS: Dict[str, Tuple[float, float]] = {
        "Sub Bass": (20.0, 60.0),
        "Bass": (60.0, 250.0),
        "Low Mid": (250.0, 500.0),
        "Mid": (500.0, 2000.0),
        "High Mid": (2000.0, 4000.0),
        "High": (4000.0, 10000.0),
        "Air": (10000.0, 20000.0),
    }

    @classmethod
    def analyze_7band_energy_db(cls, signal: np.ndarray, sample_rate: int = 48000) -> Dict[str, float]:
        """各频段电平 (dBFS)：按 Parseval 定理求频段均方功率，7 段功率之和 ≈ 信号总均方（旧版对单个 bin 取平均，数值无物理意义）"""
        if len(signal) == 0:
            return {k: -120.0 for k in cls.BANDS}
        power = cls._band_powers(signal, sample_rate)
        return {name: round(10.0 * math.log10(max(1e-12, p)), 2) for name, p in power.items()}

    @classmethod
    def analyze_7band_share_pct(cls, signal: np.ndarray, sample_rate: int = 48000) -> Dict[str, float]:
        """各频段能量占比 (%)，用于判断整体是否发闷/发薄"""
        if len(signal) == 0:
            return {k: 0.0 for k in cls.BANDS}
        power = cls._band_powers(signal, sample_rate)
        total = sum(power.values()) or 1e-20
        return {name: round(100.0 * p / total, 2) for name, p in power.items()}

    @classmethod
    def _band_powers(cls, signal: np.ndarray, sample_rate: int) -> Dict[str, float]:
        mono = 0.5 * (signal[:, 0] + signal[:, 1]) if signal.ndim == 2 else signal
        n = max(1, len(mono))
        p = (np.abs(np.fft.rfft(mono)) ** 2) * (2.0 / (n * n))
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
        return {
            name: float(p[(freqs >= f_lo) & (freqs < f_hi)].sum())
            for name, (f_lo, f_hi) in cls.BANDS.items()
        }


class DynamicMixingAndLoudness:
    """
    9.1 ~ 9.4 专业频率冲突管理、频谱选择性闪避混音 (Spectral Sidechain Ducking)、
    声音导演负空间留白与 ITU-R BS.1770-4 双级 K-Weighting 响度控制
    """

    TRACK_PRIORITIES: Dict[str, int] = {
        TrackType.DIALOGUE.value: 100,
        TrackType.IMPACT.value: 92,
        TrackType.EXPLOSION.value: 95,
        TrackType.WEAPON.value: 88,
        TrackType.MAGIC.value: 85,
        TrackType.CINEMATIC_FX.value: 80,
        TrackType.FOOTSTEP.value: 68,
        TrackType.CLOTH.value: 52,
        TrackType.ENVIRONMENT.value: 40,
        TrackType.AMBIENCE.value: 35,
        TrackType.MUSIC.value: 45,
    }

    @staticmethod
    def _k_weighting_coeffs(sample_rate: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """ITU-R BS.1770-4 K 加权两级双二阶系数（任意采样率；48kHz 时与标准表一致）"""
        # Stage 1: 头部声学高架 (+4dB @ ~1.68kHz)
        f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
        k = math.tan(math.pi * f0 / sample_rate)
        vh = 10.0 ** (gain_db / 20.0)
        vb = vh ** 0.4996667741545416
        a0 = 1.0 + k / q + k * k
        b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
        a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
        # Stage 2: RLB 高通 (~38Hz)
        f0, q = 38.13547087602444, 0.5003270373238773
        k = math.tan(math.pi * f0 / sample_rate)
        a0 = 1.0 + k / q + k * k
        b2 = np.array([1.0, -2.0, 1.0])
        a2 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])
        return [(b1, a1), (b2, a2)]

    @classmethod
    def _k_weight(cls, x: np.ndarray, sample_rate: int) -> np.ndarray:
        stages = cls._k_weighting_coeffs(sample_rate)
        if HAS_SCIPY:
            y = x.astype(np.float64)
            for b, a in stages:
                y = sp_signal.lfilter(b, a, y, axis=0)
            return y
        # 无 scipy：在频域乘以精确的双二阶幅频响应（响度只取决于功率，零相位不影响结果）
        n = x.shape[0]
        n_fft = 1 << max(1, (n - 1).bit_length())
        w = 2.0 * math.pi * np.fft.rfftfreq(n_fft)
        z = np.exp(-1j * w)
        mag = np.ones_like(w)
        for b, a in stages:
            mag *= np.abs((b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z))
        spec = np.fft.rfft(x.astype(np.float64), n=n_fft, axis=0)
        spec *= mag[:, None] if x.ndim == 2 else mag
        return np.fft.irfft(spec, n=n_fft, axis=0)[:n]

    @staticmethod
    def _true_peak(x: np.ndarray) -> float:
        """4 倍过采样真峰值 (BS.1770-4 Annex 2)"""
        if len(x) < 8:
            return float(np.max(np.abs(x))) if len(x) else 0.0
        if HAS_SCIPY:
            up = sp_signal.resample_poly(x, 4, 1, axis=0)
        else:
            # 补零到 2 的幂：任意长度（大素因子）的 FFT 会慢一个数量级
            n_fft = 1 << max(1, (x.shape[0] - 1).bit_length())
            spec = np.fft.rfft(x, n=n_fft, axis=0)
            up = np.fft.irfft(spec, n=4 * n_fft, axis=0) * 4.0
        return float(max(np.max(np.abs(up)), np.max(np.abs(x))))

    @classmethod
    def measure_loudness_and_peaks(cls, stereo: np.ndarray, sample_rate: int = 48000) -> Dict[str, Any]:
        """
        ITU-R BS.1770-4 积分响度：K 加权 → 400ms 块（75% 重叠）→ -70 LUFS 绝对门限 → -10 LU 相对门限；
        声道功率相加（立体声不做 L/R 平均，旧版平均会低估约 3dB）；真峰值为 4 倍过采样值。
        """
        if len(stereo) == 0:
            return {"integrated_lufs": -70.0, "true_peak_dbfs": -70.0, "sample_peak_dbfs": -70.0, "dc_offset": 0.0, "clipping_samples": 0}
        x = stereo if stereo.ndim == 2 else stereo[:, None]
        dc_offset = float(np.mean(x))
        centered = x - np.mean(x, axis=0, keepdims=True)

        kw = cls._k_weight(centered, sample_rate)
        n = kw.shape[0]
        block = int(0.4 * sample_rate)
        hop = int(0.1 * sample_rate)
        csum = np.concatenate([np.zeros((1, kw.shape[1])), np.cumsum(kw ** 2, axis=0)], axis=0)
        if n <= block:
            z = (csum[-1] / max(1, n))[None, :]
        else:
            starts = np.arange(0, n - block + 1, hop)
            z = (csum[starts + block] - csum[starts]) / block
        block_power = z.sum(axis=1)
        block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_power, 1e-20))
        abs_gated = block_power[block_lufs > -70.0]
        if len(abs_gated) == 0:
            integrated_lufs = -70.0
        else:
            rel_gate = -0.691 + 10.0 * math.log10(float(np.mean(abs_gated))) - 10.0
            gated = block_power[(block_lufs > -70.0) & (block_lufs > rel_gate)]
            integrated_lufs = -0.691 + 10.0 * math.log10(max(1e-20, float(np.mean(gated if len(gated) else abs_gated))))

        sample_peak = float(np.max(np.abs(centered)))
        true_peak = cls._true_peak(centered)
        return {
            "integrated_lufs": round(max(-70.0, integrated_lufs), 2),
            "true_peak_dbfs": round(20.0 * math.log10(max(1e-7, true_peak)), 2),
            "sample_peak_dbfs": round(20.0 * math.log10(max(1e-7, sample_peak)), 2),
            "dc_offset": round(dc_offset, 6),
            "clipping_samples": int(np.sum(np.abs(centered) >= 0.999)),
        }

    @classmethod
    def mix_stems_with_ducking(
        cls,
        stems: Dict[str, np.ndarray],
        total_samples: int,
        sample_rate: int = 48000,
        loudness_standard: str = LoudnessStandard.FILM.value,
        vacuum_windows: Optional[List[Dict[str, float]]] = None,
        master_glue_compression: float = 0.22,
        master_saturation: float = 0.28,
        hard_vacuum_windows: Optional[List[Dict[str, float]]] = None,
        stereo_width: float = 1.30,
        sub_mono_hz: float = 120.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if total_samples <= 0:
            return np.zeros((1024, 2), dtype=np.float32), {}

        fg_bus = np.zeros((total_samples, 2), dtype=np.float32)
        bg_bus = np.zeros((total_samples, 2), dtype=np.float32)

        for track_name, buf in stems.items():
            if buf is None or len(buf) == 0:
                continue
            n = min(total_samples, len(buf))
            prio = cls.TRACK_PRIORITIES.get(track_name, 50)
            if prio >= 75:
                fg_bus[:n] += buf[:n]
            else:
                bg_bus[:n] += buf[:n]

        # 1) 频谱选择性闪避 (Spectral Sidechain Unmasking)：
        # 将背景分为低频基底 (<250Hz) 与中高频 (>250Hz)，前景瞬态主要闪避背景中高频，避免低频氛围产生抽吸感
        fg_mono = 0.5 * (np.abs(fg_bus[:, 0]) + np.abs(fg_bus[:, 1]))
        win = max(64, int(0.030 * sample_rate))
        fg_env = np.convolve(fg_mono, np.ones(win, dtype=np.float32) / win, mode="same")
        duck_mid_high = np.clip(1.0 - 0.52 * np.minimum(1.0, fg_env * 2.4), 0.42, 1.0)[:, None]
        duck_low = np.clip(1.0 - 0.18 * np.minimum(1.0, fg_env * 2.0), 0.78, 1.0)[:, None]

        bg_low_L = DSPPrimitives.biquad_filter(bg_bus[:, 0], 250.0, sample_rate, btype="low")
        bg_low_R = DSPPrimitives.biquad_filter(bg_bus[:, 1], 250.0, sample_rate, btype="low")
        bg_low = np.stack([bg_low_L, bg_low_R], axis=-1)
        bg_high = bg_bus - bg_low
        bg_ducked = bg_low * duck_low + bg_high * duck_mid_high

        # 2) 施加 AI 声音导演高潮前微留白 (Pre-Impact Acoustic Vacuum)
        if vacuum_windows:
            for vw in vacuum_windows:
                s_idx = max(0, int(vw["vacuum_start_s"] * sample_rate))
                e_idx = min(total_samples, int(vw["vacuum_end_s"] * sample_rate))
                if e_idx > s_idx + 16:
                    atten_lin = 10.0 ** (float(vw.get("attenuation_db", -7.0)) / 20.0)
                    curve = 1.0 - (1.0 - atten_lin) * np.hanning(e_idx - s_idx).astype(np.float32)[:, None]
                    bg_ducked[s_idx:e_idx] *= curve

        master = fg_bus + bg_ducked

        # 2.5) 爆燃前硬静音抽空 (Hard Silence Vacuum Drop：全总线瞬时深拉至 -32dB，制造归零爆裂反差)
        if hard_vacuum_windows:
            for hv in hard_vacuum_windows:
                s_idx = max(0, int(hv["vacuum_start_s"] * sample_rate))
                e_idx = min(total_samples, int(hv["vacuum_end_s"] * sample_rate))
                span = e_idx - s_idx
                if span > 32:
                    atten_lin = 10.0 ** (float(hv.get("attenuation_db", -32.0)) / 20.0)
                    ramp = min(span // 4, max(16, int(0.006 * sample_rate)))
                    env = np.full(span, atten_lin, dtype=np.float32)
                    env[:ramp] = np.linspace(1.0, atten_lin, ramp, dtype=np.float32)
                    env[-ramp:] = np.linspace(atten_lin, 1.0, ramp, dtype=np.float32)
                    master[s_idx:e_idx] *= env[:, None]

        master = master - np.mean(master, axis=0, keepdims=True)
        # 120Hz 以下低频单声道锁定 + 中高频 M/S 立体声展宽
        if stereo_width != 1.0 or sub_mono_hz > 20.0:
            master = CinematicMasteringFX.mono_sub_and_ms_widen(
                master, sample_rate, sub_mono_hz=sub_mono_hz, stereo_width=stereo_width
            )
        if master_glue_compression > 0.01:
            master = CinematicMasteringFX.multiband_compress(master, sample_rate, amount=master_glue_compression)
        if master_saturation > 0.05:
            master = CinematicMasteringFX.asymmetric_saturation(master, drive=master_saturation, mix=0.32)

        # 3) ITU-R BS.1770-4 响度归一化与软膝 True-Peak Limiter
        target_cfg = LOUDNESS_TARGETS_DB.get(loudness_standard, LOUDNESS_TARGETS_DB[LoudnessStandard.FILM.value])
        target_lufs = float(target_cfg["target_lufs"])
        max_linear = 10.0 ** (target_cfg["true_peak_dbtp"] / 20.0)
        knee = 0.92 * max_linear  # 给 4 倍过采样峰值留余量

        # 响度归一化 + 软膝限幅：限幅会吃掉一部分响度，迭代两轮把积分响度拉回目标
        pre_limit = master
        gain_db = float(np.clip(target_lufs - cls.measure_loudness_and_peaks(pre_limit, sample_rate)["integrated_lufs"], -24.0, 24.0))
        for _ in range(3):
            master = knee * np.tanh(pre_limit * (10.0 ** (gain_db / 20.0)) / knee)
            measured = cls.measure_loudness_and_peaks(master, sample_rate)
            err = target_lufs - measured["integrated_lufs"]
            if abs(err) < 0.3:
                break
            gain_db = float(np.clip(gain_db + err, -24.0, 30.0))

        # 真峰值保护：仍超标则整体再压低（宁可略低于目标响度也不过真峰值）
        post_metrics = cls.measure_loudness_and_peaks(master, sample_rate)
        excess_db = post_metrics["true_peak_dbfs"] - float(target_cfg["true_peak_dbtp"])
        if excess_db > 0.0:
            master = master * (10.0 ** (-(excess_db + 0.1) / 20.0))
            post_metrics = cls.measure_loudness_and_peaks(master, sample_rate)

        post_metrics["loudness_standard"] = loudness_standard
        post_metrics["target_lufs"] = target_lufs
        post_metrics["target_true_peak_dbtp"] = float(target_cfg["true_peak_dbtp"])
        post_metrics["spectrum_7band_db"] = FrequencyManagement.analyze_7band_energy_db(master, sample_rate)
        post_metrics["spectrum_7band_share_pct"] = FrequencyManagement.analyze_7band_share_pct(master, sample_rate)
        return master.astype(np.float32), post_metrics


# ============================================================================
# 9. 音效自动质量检测与局部热修复 (Section 11: SoundQA & AutoRepair)
# ============================================================================

class SoundQAAndRepair:
    """Section 11: 自动检测 14 类音画与信号质量问题，并提供局部单事件热修复"""

    def validate_project_audio(
        self,
        sound_events: List[SoundEvent],
        event_buffers: Dict[str, np.ndarray],
        master_mix: np.ndarray,
        sample_rate: int = 48000,
        loudness_standard: Optional[str] = None,
        fps: float = 24.0,
    ) -> Dict[str, Any]:
        issues: List[Dict[str, Any]] = []
        seen_signatures: Dict[str, str] = {}
        half_frame_ms = 500.0 / max(1.0, fps)
        event_levels: Dict[str, float] = {}

        for ev in sound_events:
            buf = event_buffers.get(ev.event_id)
            if buf is None or len(buf) == 0:
                issues.append({
                    "event_id": ev.event_id,
                    "issue_type": "missing_sound",
                    "timestamp": ev.sync_timestamp,
                    "severity": "high",
                    "description": f"事件 {ev.event_id} ({ev.event_type}) 音频缓冲缺失",
                })
                continue

            peak = float(np.max(np.abs(buf)))
            if peak >= 0.998:
                issues.append({
                    "event_id": ev.event_id,
                    "issue_type": "clipping",
                    "timestamp": ev.sync_timestamp,
                    "severity": "medium",
                    "description": f"事件 {ev.event_id} 存在峰值削波 (peak={peak:.3f})",
                })
            if peak < 1e-4:
                issues.append({
                    "event_id": ev.event_id,
                    "issue_type": "excessive_silence",
                    "timestamp": ev.sync_timestamp,
                    "severity": "high",
                    "description": f"事件 {ev.event_id} 能量过低或静音",
                })

            if abs(float(buf[0, 0])) > 0.15 or abs(float(buf[-1, 0])) > 0.15:
                issues.append({
                    "event_id": ev.event_id,
                    "issue_type": "boundary_pop",
                    "timestamp": ev.sync_timestamp,
                    "severity": "low",
                    "description": f"事件 {ev.event_id} 首尾未平滑淡入淡出",
                })

            if ev.duration < 0.04 or ev.duration > 12.0:
                issues.append({
                    "event_id": ev.event_id,
                    "issue_type": "abnormal_duration",
                    "timestamp": ev.sync_timestamp,
                    "severity": "low",
                    "description": f"事件 {ev.event_id} 持续时间异常 ({ev.duration}s)",
                })

            sig_hash = hashlib.md5(buf[:min(len(buf), 2048)].tobytes()).hexdigest()
            key_type = f"{ev.event_type}:{ev.material}"
            if seen_signatures.get(key_type) == sig_hash:
                issues.append({
                    "event_id": ev.event_id,
                    "issue_type": "repetitive_sound",
                    "timestamp": ev.sync_timestamp,
                    "severity": "medium",
                    "description": f"事件 {ev.event_id} 与前序同类事件波形完全重复",
                })
            seen_signatures[key_type] = sig_hash

            # 音画不同步：时间点过早导致开头被截断，对齐点落不到目标帧
            sync_err = ev.metadata.get("sync_error_ms")
            if sync_err is not None and abs(float(sync_err)) > half_frame_ms:
                issues.append({
                    "event_id": ev.event_id,
                    "issue_type": "sync_offset",
                    "timestamp": ev.sync_timestamp,
                    "severity": "medium",
                    "description": (
                        f"事件 {ev.event_id} ({ev.event_type}) 对齐点偏离目标 {sync_err:.1f}ms（超过半帧 {half_frame_ms:.1f}ms），"
                        "通常是时间点太靠近视频开头、声音前段被截断"
                    ),
                })

            if ev.track_name not in (TrackType.AMBIENCE.value, TrackType.ENVIRONMENT.value, TrackType.MUSIC.value):
                event_levels[ev.event_id] = SourceShaping.short_term_peak_db(np.mean(buf, axis=1), sample_rate)

        # 被淹没 / 听不见：比场景中最响的前景事件低 30dB 以上
        if event_levels:
            loudest = max(event_levels.values())
            ev_by_id = {e.event_id: e for e in sound_events}
            for ev_id, lvl in event_levels.items():
                if lvl < loudest - 30.0:
                    ev = ev_by_id[ev_id]
                    issues.append({
                        "event_id": ev_id,
                        "issue_type": "inaudible_event",
                        "timestamp": ev.sync_timestamp,
                        "severity": "medium",
                        "description": f"事件 {ev_id} ({ev.event_type}) 比最响事件低 {loudest - lvl:.1f}dB，在混音中基本听不见",
                    })

        master_metrics = DynamicMixingAndLoudness.measure_loudness_and_peaks(master_mix, sample_rate)
        if loudness_standard and len(master_mix) > 1024:
            target_cfg = LOUDNESS_TARGETS_DB.get(loudness_standard, LOUDNESS_TARGETS_DB[LoudnessStandard.FILM.value])
            lufs_err = master_metrics["integrated_lufs"] - target_cfg["target_lufs"]
            if abs(lufs_err) > 1.5:
                issues.append({
                    "event_id": None,
                    "issue_type": "loudness_off_target",
                    "timestamp": 0.0,
                    "severity": "medium",
                    "description": f"母带积分响度 {master_metrics['integrated_lufs']} LUFS 偏离 {loudness_standard} 目标 {target_cfg['target_lufs']} LUFS ({lufs_err:+.1f} LU)",
                })
            if master_metrics["true_peak_dbfs"] > target_cfg["true_peak_dbtp"] + 0.3:
                issues.append({
                    "event_id": None,
                    "issue_type": "true_peak_exceeded",
                    "timestamp": 0.0,
                    "severity": "high",
                    "description": f"母带真峰值 {master_metrics['true_peak_dbfs']} dBTP 超过 {loudness_standard} 上限 {target_cfg['true_peak_dbtp']} dBTP",
                })

        # 整体发闷：场景里有本应明亮的声源（金属、破风、拔剑等），但母带 4kHz 以上能量占比过低
        bright_categories = {"metal_contact", "whoosh", "handling", "projectile"}
        if len(master_mix) > 1024 and any(get_source_category(e.event_type) in bright_categories for e in sound_events):
            share = FrequencyManagement.analyze_7band_share_pct(master_mix, sample_rate)
            hf_share = share["High"] + share["Air"]
            if hf_share < 1.5:
                issues.append({
                    "event_id": None,
                    "issue_type": "dull_spectrum",
                    "timestamp": 0.0,
                    "severity": "low",
                    "description": f"母带 4kHz 以上能量仅占 {hf_share:.2f}%，金属/破风类声音可能发闷",
                })

        passed = len([i for i in issues if i["severity"] == "high"]) == 0
        return {
            "qa_passed": passed,
            "total_events_checked": len(sound_events),
            "issue_count": len(issues),
            "issues": issues,
            "master_metrics": master_metrics,
        }

    def auto_repair_issues(
        self,
        issues: List[Dict[str, Any]],
        sound_events: List[SoundEvent],
        event_buffers: Dict[str, np.ndarray],
        sample_rate: int = 48000,
    ) -> List[Dict[str, Any]]:
        repaired_log: List[Dict[str, Any]] = []
        ev_map = {e.event_id: e for e in sound_events}

        for item in issues:
            ev_id = item.get("event_id")
            if not ev_id or ev_id not in ev_map:
                continue
            ev = ev_map[ev_id]
            buf = event_buffers.get(ev_id)
            itype = item["issue_type"]

            if itype == "clipping" and buf is not None:
                event_buffers[ev_id] = (0.85 * np.tanh(buf)).astype(np.float32)
                ev.generation_status = "repaired"
                repaired_log.append({"event_id": ev_id, "repaired_issue": itype, "action": "Applied soft-knee limiter"})
            elif itype == "boundary_pop" and buf is not None and len(buf) > 64:
                fade_len = min(128, len(buf) // 4)
                fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)[:, None]
                fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)[:, None]
                buf[:fade_len] *= fade_in
                buf[-fade_len:] *= fade_out
                event_buffers[ev_id] = buf
                ev.generation_status = "repaired"
                repaired_log.append({"event_id": ev_id, "repaired_issue": itype, "action": "Applied micro fade-in/out"})

        return repaired_log



# ============================================================================
# 9.5 v3.0 混合声源与电影后期增强核心 (AudioIO / SampleVault / AI Stem / MasteringFX)
# ============================================================================

@dataclass
class SampleLayerSpec:
    """单层真实 WAV 素材加工与叠层参数"""
    wav_path: str
    offset_ms: float = 0.0               # 相对本复合事件起点的延迟（毫秒）
    gain_db: float = 0.0                 # 本层增益 (dB)
    pitch_semitones: float = 0.0         # 半音变调 (-24 ~ +24)
    time_stretch: float = 1.0            # 独立变速倍率 (>1.0 拉长, <1.0 加快)
    pitch_mode: str = "resample"         # "resample" (降调同时拉长，电影增重) 或 "phase_vocoder" (保时长独立变调)
    reverse: bool = False                # 倒放（制作前置反向吸气 Reverse Suction）
    trim_start_s: float = 0.0            # 裁剪起点（秒）
    trim_end_s: Optional[float] = None   # 裁剪终点（秒，None 表示到末尾）
    highpass_hz: Optional[float] = None  # 高通滤波
    lowpass_hz: Optional[float] = None   # 低通滤波
    sweep_start_hz: Optional[float] = None  # 时变动态低通扫频起点 (Hz)
    sweep_end_hz: Optional[float] = None    # 时变动态低通扫频终点 (Hz)
    sweep_curve: str = "exp"                # "exp"(单向扫频) 或 "bell"(扑面打开再退潮收窄)
    fade_in_ms: float = 4.0
    fade_out_ms: float = 25.0
    pan: float = 0.0                     # 层内局部声像 (-1.0 ~ +1.0)
    saturation_drive: float = 0.0        # 单层电子管饱和激励 (0.0 ~ 4.0)
    variation_jitter: bool = False       # 自动微扰（音高 ±1.2 半音，防机关枪重复感）


class AudioIO:
    """支持 16/24/32-bit PCM & 32-bit IEEE Float WAV 读取与自动重采样"""

    @staticmethod
    def read_wav(file_path: str, target_sr: int = 48000) -> Tuple[np.ndarray, int]:
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"WAV 文件不存在: {file_path}")
        with open(file_path, "rb") as f:
            header = f.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                raise ValueError(f"不是有效的 WAV 文件: {file_path}")

        audio: Optional[np.ndarray] = None
        src_sr = target_sr
        try:
            with wave.open(file_path, "rb") as wf:
                src_sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            elif sw == 3:
                b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
                signed = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
                signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
                arr = signed.astype(np.float32) / 8388608.0
            elif sw == 4:
                arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
            elif sw == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                raise ValueError(f"不支持的 WAV 位深: {sw * 8}-bit")
            audio = arr.reshape(-1, n_ch)
        except wave.Error:
            audio, src_sr = AudioIO._read_ieee_float_wav(file_path)

        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]

        if src_sr != target_sr and len(audio) > 0:
            audio = AudioIO.resample(audio, src_sr, target_sr)
        return np.nan_to_num(audio.astype(np.float32)), target_sr

    @staticmethod
    def _read_ieee_float_wav(file_path: str) -> Tuple[np.ndarray, int]:
        with open(file_path, "rb") as f:
            data = f.read()
        pos, fmt_tag, n_ch, sr, bits, pcm_data = 12, 1, 2, 48000, 32, b""
        while pos + 8 <= len(data):
            cid = data[pos:pos + 4]
            csz = struct.unpack("<I", data[pos + 4:pos + 8])[0]
            body = data[pos + 8:pos + 8 + csz]
            if cid == b"fmt ":
                fmt_tag, n_ch, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            elif cid == b"data":
                pcm_data = body
                break
            pos += 8 + csz + (csz % 2)
        if fmt_tag == 3 and bits == 32:
            return np.frombuffer(pcm_data, dtype="<f4").astype(np.float32).reshape(-1, n_ch), sr
        raise ValueError(f"不支持的 WAV 编码格式: format={fmt_tag}, bits={bits}")

    @staticmethod
    def resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
        if src_sr == dst_sr or len(audio) == 0:
            return audio.astype(np.float32)
        if HAS_SCIPY:
            g = math.gcd(int(src_sr), int(dst_sr))
            return sp_signal.resample_poly(audio, int(dst_sr) // g, int(src_sr) // g, axis=0).astype(np.float32)
        n_out = max(1, int(round(len(audio) * dst_sr / src_sr)))
        x_old = np.linspace(0.0, 1.0, len(audio), dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        if audio.ndim == 1:
            return np.interp(x_new, x_old, audio).astype(np.float32)
        return np.stack([np.interp(x_new, x_old, audio[:, c]) for c in range(audio.shape[1])], axis=-1).astype(np.float32)


class CinematicMasteringFX:
    """电影/3A 游戏质感后期三板斧：非对称电子管饱和、瞬态整形器、三段动态压缩"""

    @staticmethod
    def _filter_stereo(stereo: np.ndarray, cutoff_hz: float, sample_rate: int, btype: str) -> np.ndarray:
        if stereo.ndim == 1:
            return DSPPrimitives.biquad_filter(stereo, cutoff_hz, sample_rate, btype=btype)
        return np.stack([
            DSPPrimitives.biquad_filter(stereo[:, 0], cutoff_hz, sample_rate, btype=btype),
            DSPPrimitives.biquad_filter(stereo[:, 1], cutoff_hz, sample_rate, btype=btype),
        ], axis=-1).astype(np.float32)

    @staticmethod
    def asymmetric_saturation(signal: np.ndarray, drive: float = 1.2, mix: float = 0.55) -> np.ndarray:
        if drive <= 0.05 or mix <= 0.0:
            return signal.astype(np.float32)
        x = signal.astype(np.float32)
        bias = 0.12 * min(2.0, drive)
        wet = np.tanh(x * (1.0 + drive) + bias) - math.tanh(bias)
        wet = wet / max(1.0, 1.0 + 0.35 * drive)
        out = (1.0 - mix) * x + mix * wet
        out = out - np.mean(out, axis=0, keepdims=True)
        return out.astype(np.float32)

    @staticmethod
    def _smooth_env(x_abs: np.ndarray, sample_rate: int, time_ms: float) -> np.ndarray:
        k = max(2, min(len(x_abs), int(time_ms * 0.001 * sample_rate)))
        kernel = np.exp(-np.arange(k, dtype=np.float32) / max(1.0, k / 3.0))
        kernel /= float(np.sum(kernel))
        n_fft = 1 << (len(x_abs) + k - 1).bit_length()
        env = np.fft.irfft(np.fft.rfft(x_abs, n_fft) * np.fft.rfft(kernel, n_fft), n_fft)[:len(x_abs)]
        return np.maximum(env, 1e-6).astype(np.float32)

    @classmethod
    def transient_shaper(cls, stereo: np.ndarray, sample_rate: int, attack_db: float = 2.5, sustain_db: float = 0.0) -> np.ndarray:
        if (abs(attack_db) < 0.1 and abs(sustain_db) < 0.1) or len(stereo) < 64:
            return stereo.astype(np.float32)
        mono_abs = np.mean(np.abs(stereo), axis=-1) if stereo.ndim == 2 else np.abs(stereo)
        fast_env = cls._smooth_env(mono_abs, sample_rate, time_ms=2.5)
        slow_env = cls._smooth_env(mono_abs, sample_rate, time_ms=42.0)
        ratio = np.clip((fast_env - slow_env) / (slow_env + 1e-4), -1.0, 2.5)
        gain_lin = (10.0 ** ((attack_db * np.clip(ratio, 0.0, 1.0) + sustain_db * np.clip(-ratio, 0.0, 1.0)) / 20.0)).astype(np.float32)
        return (stereo * (gain_lin[:, None] if stereo.ndim == 2 else gain_lin)).astype(np.float32)

    @classmethod
    def multiband_compress(cls, stereo: np.ndarray, sample_rate: int, amount: float = 0.35, low_split_hz: float = 200.0, high_split_hz: float = 3200.0) -> np.ndarray:
        if amount <= 0.01 or len(stereo) < 128:
            return stereo.astype(np.float32)
        amount = float(np.clip(amount, 0.0, 1.0))
        low = cls._filter_stereo(stereo, low_split_hz, sample_rate, "low")
        high = cls._filter_stereo(stereo, high_split_hz, sample_rate, "high")
        mid = stereo - low - high

        def _comp(band: np.ndarray, thresh_db: float, ratio: float, makeup_db: float, rel_ms: float) -> np.ndarray:
            env = cls._smooth_env(np.mean(np.abs(band), axis=-1), sample_rate, time_ms=rel_ms)
            over = np.maximum(0.0, 20.0 * np.log10(np.maximum(env, 1e-6)) - thresh_db)
            gain = (10.0 ** ((-over * (1.0 - 1.0 / ratio) + makeup_db) / 20.0)).astype(np.float32)
            return band * gain[:, None]

        wet = _comp(low, -18.0, 3.5, 2.0, 65.0) + _comp(mid, -16.0, 3.0, 1.6, 40.0) + _comp(high, -20.0, 3.2, 2.4, 25.0)
        return ((1.0 - amount) * stereo + amount * wet).astype(np.float32)

    @classmethod
    def dynamic_lowpass_sweep(
        cls,
        stereo: np.ndarray,
        sample_rate: int,
        start_hz: float,
        end_hz: float,
        curve: str = "exp",
    ) -> np.ndarray:
        """50% Overlap-Add 连续时变低通扫频（支持 exp 单向扫频与 bell 扑面打开再退潮收窄）"""
        n = len(stereo)
        if n < 128 or (curve != "bell" and abs(start_hz - end_hz) < 20.0):
            return stereo.astype(np.float32)
        f0 = float(np.clip(start_hz, 80.0, sample_rate * 0.46))
        f1 = float(np.clip(end_hz, 80.0, sample_rate * 0.46))
        if curve == "bell":
            # 0 -> 30% 快速打开至 max(f0, f1) 扑面逼近，30% -> 100% 回落至 min(f0, f1) 远去热浪
            peak_idx = max(16, int(n * 0.30))
            f_hi, f_lo = max(f0, f1), min(f0, f1)
            c1 = np.exp(np.linspace(math.log(max(f_lo * 1.4, 300.0)), math.log(f_hi), peak_idx, dtype=np.float32))
            c2 = np.exp(np.linspace(math.log(f_hi), math.log(f_lo), n - peak_idx, dtype=np.float32))
            freq_curve = np.concatenate([c1, c2])
        else:
            freq_curve = np.exp(np.linspace(math.log(f0), math.log(f1), n, dtype=np.float32))

        win_size = min(1024, max(128, (n // 12) * 2))
        hop = max(64, win_size // 2)
        hann = np.hanning(win_size).astype(np.float32)
        out = np.zeros((n + win_size, 2), dtype=np.float32)
        norm_w = np.zeros(n + win_size, dtype=np.float32)
        padded = np.pad(stereo.astype(np.float32), ((0, win_size), (0, 0)))

        for s in range(0, n, hop):
            mid = min(n - 1, s + hop)
            fc = float(freq_curve[mid])
            chunk = padded[s:s + win_size]
            filt = cls._filter_stereo(chunk, fc, sample_rate, "low")
            out[s:s + win_size] += filt * hann[:, None]
            norm_w[s:s + win_size] += hann

        return (out[:n] / np.maximum(1e-4, norm_w[:n])[:, None]).astype(np.float32)

    @classmethod
    def mono_sub_and_ms_widen(
        cls,
        stereo: np.ndarray,
        sample_rate: int,
        sub_mono_hz: float = 120.0,
        stereo_width: float = 1.35,
    ) -> np.ndarray:
        """电影三段式 M/S 空间塑形：<120Hz 纯单声道锁定，120~800Hz 稳固主体，800Hz~6.5kHz 重点立体声展宽"""
        if stereo.ndim != 2 or len(stereo) < 64:
            return stereo.astype(np.float32)
        sub = cls._filter_stereo(stereo, sub_mono_hz, sample_rate, "low")
        rest = stereo - sub
        low_mid = cls._filter_stereo(rest, 800.0, sample_rate, "low")
        high_zone = rest - low_mid

        # 1) <120Hz 纯单声道锁定
        sub_m = 0.5 * (sub[:, 0] + sub[:, 1])
        sub_mono = np.stack([sub_m, sub_m], axis=-1)

        # 2) 120~800Hz 稳固中低频核（极轻度宽度 1.05x，不发散）
        w_core = 1.0 + 0.15 * (float(np.clip(stereo_width, 0.5, 2.2)) - 1.0)
        lm_m, lm_s = 0.5 * (low_mid[:, 0] + low_mid[:, 1]), 0.5 * (low_mid[:, 0] - low_mid[:, 1]) * w_core
        low_mid_out = np.stack([lm_m + lm_s, lm_m - lm_s], axis=-1)

        # 3) >800Hz 火海/火星/金属锋芒重点 M/S 展宽
        w_hi = float(np.clip(stereo_width, 0.5, 2.2))
        hi_m, hi_s = 0.5 * (high_zone[:, 0] + high_zone[:, 1]), 0.5 * (high_zone[:, 0] - high_zone[:, 1]) * w_hi
        high_out = np.stack([hi_m + hi_s, hi_m - hi_s], axis=-1)
        return (sub_mono + low_mid_out + high_out).astype(np.float32)


class SampleVaultEngine:
    """真实 WAV 素材库引擎：加载、变调/变速、倒放、EQ、多层叠层与按动作名自动检索"""

    @staticmethod
    def _phase_vocoder_stretch_mono(x: np.ndarray, stretch_factor: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
        if abs(stretch_factor - 1.0) < 0.01 or len(x) < n_fft:
            return x.astype(np.float32)
        window = np.hanning(n_fft).astype(np.float32)
        pad = n_fft
        xp = np.pad(x, (pad, pad))
        n_frames = 1 + (len(xp) - n_fft) // hop
        if n_frames < 3:
            return x.astype(np.float32)
        frames = np.lib.stride_tricks.as_strided(
            xp, shape=(n_frames, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
        ) * window[None, :]
        stft = np.fft.rfft(frames, axis=1)
        mag, phase = np.abs(stft), np.angle(stft)
        omega = 2.0 * math.pi * hop * np.arange(stft.shape[1], dtype=np.float64) / n_fft
        time_steps = np.arange(0.0, n_frames - 1.001, 1.0 / stretch_factor)
        out_len = len(time_steps) * hop + n_fft
        out = np.zeros(out_len, dtype=np.float64)
        win_sum = np.zeros(out_len, dtype=np.float64)
        phase_acc = phase[0].astype(np.float64).copy()
        for out_idx, t_step in enumerate(time_steps):
            i0 = int(math.floor(t_step))
            i1 = min(n_frames - 1, i0 + 1)
            frac = t_step - i0
            m = (1.0 - frac) * mag[i0] + frac * mag[i1]
            dp = phase[i1] - phase[i0] - omega
            dp -= 2.0 * math.pi * np.round(dp / (2.0 * math.pi))
            phase_acc += omega + dp
            pos = out_idx * hop
            out[pos:pos + n_fft] += np.fft.irfft(m * np.exp(1j * phase_acc), n=n_fft) * window
            win_sum[pos:pos + n_fft] += window ** 2
        out = out / np.maximum(1e-4, win_sum)
        target_len = max(16, int(round(len(x) * stretch_factor)))
        start_trim = max(0, min(len(out) - target_len, int(pad * stretch_factor)))
        return out[start_trim:start_trim + target_len].astype(np.float32)

    @classmethod
    def pitch_and_stretch(cls, stereo: np.ndarray, pitch_semitones: float = 0.0, time_stretch: float = 1.0, pitch_mode: str = "resample") -> np.ndarray:
        out = stereo.astype(np.float32)
        pitch_ratio = 2.0 ** (pitch_semitones / 12.0)
        if pitch_mode == "phase_vocoder":
            total_stretch = time_stretch * pitch_ratio
            if abs(total_stretch - 1.0) > 0.015:
                out = np.stack([
                    cls._phase_vocoder_stretch_mono(out[:, 0], total_stretch),
                    cls._phase_vocoder_stretch_mono(out[:, 1], total_stretch),
                ], axis=-1)
            if abs(pitch_ratio - 1.0) > 0.005:
                n_new = max(16, int(round(len(out) / pitch_ratio)))
                x_old, x_new = np.linspace(0.0, 1.0, len(out)), np.linspace(0.0, 1.0, n_new)
                out = np.stack([np.interp(x_new, x_old, out[:, 0]), np.interp(x_new, x_old, out[:, 1])], axis=-1)
        else:
            if abs(pitch_ratio - 1.0) > 0.005:
                n_new = max(16, int(round(len(out) / pitch_ratio)))
                x_old, x_new = np.linspace(0.0, 1.0, len(out)), np.linspace(0.0, 1.0, n_new)
                out = np.stack([np.interp(x_new, x_old, out[:, 0]), np.interp(x_new, x_old, out[:, 1])], axis=-1)
            if abs(time_stretch - 1.0) > 0.015:
                out = np.stack([
                    cls._phase_vocoder_stretch_mono(out[:, 0], time_stretch),
                    cls._phase_vocoder_stretch_mono(out[:, 1], time_stretch),
                ], axis=-1)
        return out.astype(np.float32)

    @classmethod
    def process_single_layer(cls, spec: SampleLayerSpec, sample_rate: int = 48000, variation_seed: int = 0) -> np.ndarray:
        audio, _ = AudioIO.read_wav(spec.wav_path, target_sr=sample_rate)
        s_idx = max(0, int(spec.trim_start_s * sample_rate))
        e_idx = len(audio) if spec.trim_end_s is None else min(len(audio), int(spec.trim_end_s * sample_rate))
        if e_idx <= s_idx + 8:
            raise ValueError(f"素材裁剪区间过短: {spec.wav_path}")
        audio = audio[s_idx:e_idx]

        pitch_st = float(spec.pitch_semitones)
        if spec.variation_jitter:
            pitch_st += float(np.random.default_rng(variation_seed).uniform(-1.2, 1.2))
        audio = cls.pitch_and_stretch(audio, pitch_semitones=pitch_st, time_stretch=spec.time_stretch, pitch_mode=spec.pitch_mode)
        if spec.reverse:
            audio = audio[::-1].copy()
        if spec.highpass_hz is not None and spec.highpass_hz > 15.0:
            audio = CinematicMasteringFX._filter_stereo(audio, spec.highpass_hz, sample_rate, "high")
        if spec.lowpass_hz is not None and spec.lowpass_hz < sample_rate * 0.48:
            audio = CinematicMasteringFX._filter_stereo(audio, spec.lowpass_hz, sample_rate, "low")
        if spec.sweep_start_hz is not None and spec.sweep_end_hz is not None:
            audio = CinematicMasteringFX.dynamic_lowpass_sweep(audio, sample_rate, spec.sweep_start_hz, spec.sweep_end_hz, curve=spec.sweep_curve)
        if spec.saturation_drive > 0.05:
            audio = CinematicMasteringFX.asymmetric_saturation(audio, drive=spec.saturation_drive, mix=0.7)

        fi = min(len(audio) // 3, int(spec.fade_in_ms * 0.001 * sample_rate))
        fo = min(len(audio) // 3, int(spec.fade_out_ms * 0.001 * sample_rate))
        if fi > 2:
            audio[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
        if fo > 2:
            audio[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

        gain_lin = 10.0 ** (spec.gain_db / 20.0)
        angle = (float(np.clip(spec.pan, -1.0, 1.0)) + 1.0) * (0.25 * math.pi)
        audio[:, 0] *= gain_lin * math.cos(angle) * math.sqrt(2.0)
        audio[:, 1] *= gain_lin * math.sin(angle) * math.sqrt(2.0)
        return audio.astype(np.float32)

    @classmethod
    def render_layered_sfx(
        cls,
        layers: List[SampleLayerSpec],
        sample_rate: int = 48000,
        attack_db: float = 0.0,
        sustain_db: float = 0.0,
        bus_saturation: float = 0.0,
        multiband_amount: float = 0.0,
        variation_seed: int = 0,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        if not layers:
            raise ValueError("layers 不能为空")
        rendered, reports, max_end = [], [], 0
        for idx, spec in enumerate(layers):
            buf = cls.process_single_layer(spec, sample_rate=sample_rate, variation_seed=variation_seed + idx * 17)
            s_samp = max(0, int(round(spec.offset_ms * 0.001 * sample_rate)))
            rendered.append((s_samp, buf))
            max_end = max(max_end, s_samp + len(buf))
            reports.append({
                "layer_index": idx, "wav_file": os.path.basename(spec.wav_path),
                "offset_ms": spec.offset_ms, "pitch_semitones": spec.pitch_semitones,
                "time_stretch": spec.time_stretch, "reverse": spec.reverse,
                "duration_s": round(len(buf) / sample_rate, 3),
            })
        mix = np.zeros((max_end, 2), dtype=np.float32)
        for s_samp, buf in rendered:
            mix[s_samp:s_samp + len(buf)] += buf
        if abs(attack_db) >= 0.1 or abs(sustain_db) >= 0.1:
            mix = CinematicMasteringFX.transient_shaper(mix, sample_rate, attack_db=attack_db, sustain_db=sustain_db)
        if bus_saturation > 0.05:
            mix = CinematicMasteringFX.asymmetric_saturation(mix, drive=bus_saturation, mix=0.6)
        if multiband_amount > 0.01:
            mix = CinematicMasteringFX.multiband_compress(mix, sample_rate, amount=multiband_amount)
        peak = float(np.max(np.abs(mix)))
        if peak > 0.92:
            mix = mix * (0.92 / peak)
        return mix.astype(np.float32), reports

    @staticmethod
    def find_matching_samples(vault_dir: Optional[str], action_type: str) -> List[str]:
        """按动作名在素材库中自动匹配真实 WAV（优先子目录 vault/<action_type>/*.wav，其次文件名包含 <action_type>）"""
        if not vault_dir or not os.path.isdir(vault_dir):
            return []
        token = action_type.lower().strip()
        sub_dir = os.path.join(vault_dir, token)
        matches: List[str] = []
        if os.path.isdir(sub_dir):
            for fname in sorted(os.listdir(sub_dir)):
                if fname.lower().endswith(".wav"):
                    matches.append(os.path.join(sub_dir, fname))
        if matches:
            return matches
        for root, _, files in os.walk(vault_dir):
            for fname in sorted(files):
                if fname.lower().endswith(".wav") and token in fname.lower():
                    matches.append(os.path.join(root, fname))
        return matches

    @staticmethod
    def inspect_vault_directory(vault_dir: str, sample_rate: int = 48000) -> Dict[str, Any]:
        if not os.path.isdir(vault_dir):
            raise FileNotFoundError(f"素材库目录不存在: {vault_dir}")
        entries: List[Dict[str, Any]] = []
        for root, _, files in os.walk(vault_dir):
            for fname in sorted(files):
                if not fname.lower().endswith(".wav"):
                    continue
                fp = os.path.join(root, fname)
                rel = os.path.relpath(fp, vault_dir)
                try:
                    buf, sr = AudioIO.read_wav(fp, target_sr=sample_rate)
                    mono = 0.5 * (buf[:, 0] + buf[:, 1])
                    spec = np.abs(np.fft.rfft(mono))
                    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
                    centroid = float(np.sum(freqs * spec) / max(1e-6, np.sum(spec)))
                    entries.append({
                        "file": rel, "abs_path": os.path.abspath(fp),
                        "duration_s": round(len(mono) / sr, 3),
                        "spectral_centroid_hz": round(centroid, 1),
                    })
                except Exception as exc:
                    entries.append({"file": rel, "error": str(exc)})
        return {"vault_dir": os.path.abspath(vault_dir), "total_wavs": len(entries), "samples": entries}


class AIAudioProviderAdapter:
    """外部 AI 音效模型干声适配器（local_wav / elevenlabs / http_webhook + SHA-256 缓存）"""

    def __init__(self, cache_dir: str) -> None:
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.custom_handlers: Dict[str, Callable[[str, float, Dict[str, Any]], bytes]] = {}

    def register_provider(self, name: str, handler: Callable[[str, float, Dict[str, Any]], bytes]) -> None:
        self.custom_handlers[name] = handler

    def fetch_or_generate_stem(
        self,
        provider: str,
        prompt: str = "",
        duration_s: float = 3.0,
        local_wav_path: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, bool]:
        if provider == "local_wav":
            if not local_wav_path or not os.path.isfile(local_wav_path):
                raise FileNotFoundError(f"local_wav 模式需要存在的本地干声路径: {local_wav_path}")
            return os.path.abspath(local_wav_path), True

        key = hashlib.sha256(
            json.dumps({"p": provider, "prompt": prompt, "dur": round(duration_s, 2), "extra": extra_params or {}}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        cached = os.path.join(self.cache_dir, f"ai_{provider}_{key}.wav")
        if os.path.isfile(cached):
            return cached, True

        if provider in self.custom_handlers:
            with open(cached, "wb") as f:
                f.write(self.custom_handlers[provider](prompt, duration_s, extra_params or {}))
            return cached, False

        if provider == "elevenlabs":
            api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("使用 elevenlabs provider 需要设置环境变量 ELEVENLABS_API_KEY。")
            payload = json.dumps({
                "text": prompt, "duration_seconds": max(0.5, min(22.0, duration_s)),
                "prompt_influence": float((extra_params or {}).get("prompt_influence", 0.45)),
            }).encode("utf-8")
            req = urllib.request.Request(
                "https://api.elevenlabs.io/v1/sound-generation",
                data=payload, headers={"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "audio/wav"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                with open(cached, "wb") as f:
                    f.write(resp.read())
            return cached, False

        if provider == "http_webhook":
            if not endpoint_url:
                raise ValueError("http_webhook provider 需要提供 endpoint_url。")
            payload = json.dumps({"prompt": prompt, "duration_s": duration_s, **(extra_params or {})}).encode("utf-8")
            req = urllib.request.Request(endpoint_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=120) as resp:
                with open(cached, "wb") as f:
                    f.write(resp.read())
            return cached, False

        raise ValueError(f"不支持的 AI provider: {provider}")




class IRVaultManager:
    """真实空间脉冲响应 (IR) 目录自动检索器：按 environment_type 自动匹配 OpenAIR 等真实录音 IR WAV"""

    ENV_IR_KEYWORDS: Dict[str, List[str]] = {
        EnvironmentType.UNDERGROUND_CAVE.value: ["underground_cave", "cave", "cavern", "grotto"],
        EnvironmentType.CASTLE.value: ["castle", "cathedral", "church", "stone_hall"],
        EnvironmentType.LARGE_HALL.value: ["large_hall", "hall", "auditorium", "concert"],
        EnvironmentType.SMALL_ROOM.value: ["small_room", "room", "studio", "chamber"],
        EnvironmentType.TUNNEL.value: ["tunnel", "bunker", "corridor", "subway"],
        EnvironmentType.VALLEY.value: ["valley", "canyon", "mountain", "cliff"],
        EnvironmentType.FOREST.value: ["forest", "woods", "outdoor"],
        EnvironmentType.CITY_STREET.value: ["city_street", "street", "alley", "urban"],
        EnvironmentType.METAL_SPACE.value: ["metal_space", "hangar", "warehouse", "factory", "metal"],
        EnvironmentType.OPEN_BATTLEFIELD.value: ["open_battlefield", "field", "open_air"],
    }

    @classmethod
    def find_ir_for_environment(cls, ir_vault_dir: Optional[str], environment_type: str) -> Optional[str]:
        if not ir_vault_dir or not os.path.isdir(ir_vault_dir):
            return None
        keywords = cls.ENV_IR_KEYWORDS.get(environment_type, [environment_type.lower()])
        all_wavs: List[str] = []
        for root, _, files in os.walk(ir_vault_dir):
            for fname in sorted(files):
                if fname.lower().endswith(".wav"):
                    all_wavs.append(os.path.join(root, fname))
        for kw in keywords:
            for fp in all_wavs:
                if kw in os.path.basename(fp).lower():
                    return fp
        return None


class EnvironmentInteractionEngine:
    """
    维度 3：环境物理互动微声生成器
    在爆炸、巨龙吐息、重击等高能量事件后，自动生成比主声低 15~18 dB 的真实环境物理反馈：
    - 洞穴 / 城堡 / 隧道 -> 洞顶/岩壁被声波震落的细碎落石多段弹跳 + 岩尘散落
    - 森林 -> 树叶震颤沙沙声与细枝折断
    若 sample_vault_dir 中存在对应真实落石/树叶 WAV 则优先使用，否则自动物理合成。
    """

    @staticmethod
    def synthesize_falling_pebbles_stereo(
        sample_rate: int = 48000,
        duration_s: float = 2.4,
        num_rocks: int = 16,
        seed: int = 90901,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n = max(512, int(duration_s * sample_rate))
        L = np.zeros(n, dtype=np.float32)
        R = np.zeros(n, dtype=np.float32)
        stone_modes = [310.0, 690.0, 1480.0, 2950.0, 5200.0]

        for _ in range(num_rocks):
            t0 = float(rng.uniform(0.04, max(0.2, duration_s - 0.6)))
            pan = float(rng.uniform(0.10, 0.90))
            size_pitch = float(rng.uniform(0.65, 1.75))
            amp = float(rng.uniform(0.25, 0.92))
            dt_b = float(rng.uniform(0.085, 0.165))
            cur_t, cur_amp = t0, amp
            for _b in range(4):
                pos = int(cur_t * sample_rate)
                b_len = min(n - pos, int(0.052 * sample_rate))
                if b_len < 32:
                    break
                pulse = DSPPrimitives.hertzian_contact_pulse(b_len, sample_rate, 0.0018, 0.92, rng=rng)
                ring = DSPPrimitives.modal_resonator_bank(
                    b_len, sample_rate, [m * size_pitch for m in stone_modes],
                    [0.9, 0.75, 0.55, 0.35, 0.2], decay_s=0.018 / math.sqrt(size_pitch),
                    dispersion_strength=0.04, beating_hz=0.0, rng=rng,
                )
                grit = DSPPrimitives.biquad_filter(
                    DSPPrimitives.pink_noise(b_len, rng=rng) * np.exp(-np.linspace(0, 8.0, b_len, dtype=np.float32)),
                    (1400.0, 7800.0), sample_rate, "band",
                )
                hit = (0.55 * pulse + 0.70 * ring + 0.45 * grit) * cur_amp
                L[pos:pos + b_len] += hit * (1.0 - pan)
                R[pos:pos + b_len] += hit * pan
                cur_t += dt_b
                dt_b *= 0.62
                cur_amp *= 0.52

        st = np.stack([L, R], axis=-1).astype(np.float32)
        pk = float(np.max(np.abs(st)))
        return (st * (0.85 / pk)).astype(np.float32) if pk > 1e-6 else st

    @staticmethod
    def synthesize_foliage_shake_stereo(sample_rate: int = 48000, duration_s: float = 1.8, seed: int = 90902) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n = max(512, int(duration_s * sample_rate))
        t = np.arange(n, dtype=np.float32) / sample_rate
        env = np.clip(t / 0.12, 0.0, 1.0) * np.exp(-t / 0.65)
        L = DSPPrimitives.biquad_filter(DSPPrimitives.pink_noise(n, rng=rng), (1800.0, 9200.0), sample_rate, "band") * env
        R = DSPPrimitives.biquad_filter(DSPPrimitives.pink_noise(n, rng=rng), (1800.0, 9200.0), sample_rate, "band") * env
        st = np.stack([L, R], axis=-1).astype(np.float32)
        pk = float(np.max(np.abs(st)))
        return (st * (0.75 / pk)).astype(np.float32) if pk > 1e-6 else st




# =============================================================================
# v3.6 Open-License Real Microphone Foley Fetcher & Real-Sample Footstep Engine
# =============================================================================
class OpenRealFoleyFetcher:
    """
    自动拉取开源真实麦克风实录干声（CC0 / Wikimedia Commons / Kenney CC0 棚录）
    并统一转码缓存为 48kHz 16-bit 立体声 WAV，供 SoundForge 混音与母带管线直接调用。
    """

    USER_AGENT = (
        "Mozilla/5.0 (compatible; Google-Agent; "
        "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
    )

    CURATED_OPEN_REAL_FOLEY: Dict[str, List[Dict[str, str]]] = {
        "snow": [
            {
                "id": "snow_walk_real",
                "ext": ".mp3",
                "url": "https://upload.wikimedia.org/wikipedia/commons/e/e7/Walking_through_snow.mp3",
                "license": "Wikimedia Commons (Open Audio)",
            },
            {
                "id": "snow_step_kenney",
                "ext": ".wav",
                "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/footstep-snow.wav",
                "license": "Kenney.nl CC0",
            },
        ],
        "gravel": [
            {
                "id": "gravel_walk_gs",
                "ext": ".mp3",
                "url": "https://upload.wikimedia.org/wikipedia/commons/0/01/Walking_on_gravel_%28Gravity_Sound%29.mp3",
                "license": "Wikimedia Commons (Open Audio)",
            },
            {
                "id": "gravel_walk_cc0",
                "ext": ".ogg",
                "url": "https://upload.wikimedia.org/wikipedia/commons/9/93/Walking-on-gravel-38827.ogg",
                "license": "CC0 (Wikimedia Commons)",
            },
        ],
        "wood_floor": [
            {
                "id": "wood_step_1",
                "ext": ".wav",
                "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/footstep-wood-1.wav",
                "license": "Kenney.nl CC0",
            },
            {
                "id": "wood_step_2",
                "ext": ".wav",
                "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/footstep-wood-2.wav",
                "license": "Kenney.nl CC0",
            },
            {
                "id": "wood_step_hard",
                "ext": ".ogg",
                "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/footstep04.ogg",
                "license": "Kenney.nl CC0",
            },
            {
                "id": "wood_creak_1",
                "ext": ".ogg",
                "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/creak1.ogg",
                "license": "Kenney.nl CC0",
            },
            {
                "id": "wood_creak_2",
                "ext": ".ogg",
                "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/creak2.ogg",
                "license": "Kenney.nl CC0",
            },
        ],
        "puddle": [
            {
                "id": "water_splash_real",
                "ext": ".mp3",
                "url": "https://upload.wikimedia.org/wikipedia/commons/9/9c/Atmo_%E2%80%93_Wasserplatsch.mp3",
                "license": "Wikimedia Commons (Open Audio)",
            },
            {
                "id": "water_drop_real",
                "ext": ".wav",
                "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/water-drop.wav",
                "license": "Open CC0",
            },
            {
                "id": "concrete_step_kenney",
                "ext": ".wav",
                "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/footstep-concrete.wav",
                "license": "Kenney.nl CC0",
            },
        ],
    }

    SURFACE_ALIASES: Dict[str, str] = {
        "snow": "snow",
        "雪地": "snow",
        "雪地踩踏": "snow",
        "gravel": "gravel",
        "碎石": "gravel",
        "碎石路": "gravel",
        "wood": "wood_floor",
        "wood_floor": "wood_floor",
        "木地板": "wood_floor",
        "puddle": "puddle",
        "water": "puddle",
        "浅水洼": "puddle",
        "水洼": "puddle",
    }

    @classmethod
    def _download_bytes(cls, url: str, timeout: int = 20, retries: int = 3) -> bytes:
        import time as _time
        import urllib.request
        last_err = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": cls.USER_AGENT, "Connection": "close"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read()
            except Exception as exc:
                last_err = exc
                if attempt + 1 < retries:
                    _time.sleep(0.4 * (attempt + 1))
        raise last_err

    @classmethod
    def _transcode_to_48k_stereo_wav(cls, src_path: str, dst_wav: str) -> str:
        import subprocess
        import shutil
        if shutil.which("ffmpeg"):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", src_path, "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", dst_wav,
                ],
                check=True,
            )
            return dst_wav
        if src_path.lower().endswith(".wav"):
            shutil.copyfile(src_path, dst_wav)
            return dst_wav
        raise RuntimeError("ffmpeg is required to transcode non-WAV audio files to 48kHz WAV.")

    @classmethod
    def search_wikimedia_audio(cls, query: str, limit: int = 4) -> List[Dict[str, str]]:
        import json as _json
        import urllib.parse
        api = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
            "action": "query",
            "generator": "search",
            "gsrsearch": f"{query} filetype:audio",
            "gsrnamespace": "6",
            "gsrlimit": str(max(1, min(limit, 10))),
            "prop": "imageinfo",
            "iiprop": "url|size|mime",
            "format": "json",
        })
        data = _json.loads(cls._download_bytes(api, timeout=15).decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        hits: List[Dict[str, str]] = []
        for p in pages.values():
            ii = (p.get("imageinfo") or [{}])[0]
            mime = ii.get("mime", "")
            url = (ii.get("url") or "").split("?")[0]
            if url and any(k in mime for k in ["audio", "ogg", "mpeg", "wav", "flac"]):
                ext = os.path.splitext(url)[1].lower() or ".ogg"
                safe_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", p.get("title", "audio").replace("File:", ""))[:48]
                hits.append({
                    "id": safe_id,
                    "ext": ext,
                    "url": url,
                    "license": "Wikimedia Commons",
                })
        return hits

    @classmethod
    def fetch_real_foley(cls, slot_or_query: str, vault_dir: str, limit: int = 4) -> Dict[str, Any]:
        os.makedirs(vault_dir, exist_ok=True)
        canonical = cls.SURFACE_ALIASES.get(slot_or_query.strip().lower(), None)
        if canonical is None:
            canonical = cls.SURFACE_ALIASES.get(slot_or_query.strip(), None)

        if canonical and canonical in cls.CURATED_OPEN_REAL_FOLEY:
            entries = cls.CURATED_OPEN_REAL_FOLEY[canonical]
            mode = "curated_open_registry"
        else:
            entries = cls.search_wikimedia_audio(slot_or_query, limit=limit)
            mode = "wikimedia_commons_live_search"

        cached_files: List[Dict[str, str]] = []
        errors: List[str] = []
        for item in entries:
            wav_path = os.path.join(vault_dir, f"{item['id']}_48k.wav")
            if os.path.isfile(wav_path) and os.path.getsize(wav_path) > 1024:
                cached_files.append({
                    "id": item["id"],
                    "wav_path": wav_path,
                    "license": item.get("license", "Open"),
                    "status": "cache_hit",
                })
                continue
            raw_path = os.path.join(vault_dir, f"{item['id']}{item['ext']}")
            try:
                data = cls._download_bytes(item["url"], timeout=20)
                with open(raw_path, "wb") as f:
                    f.write(data)
                cls._transcode_to_48k_stereo_wav(raw_path, wav_path)
                cached_files.append({
                    "id": item["id"],
                    "wav_path": wav_path,
                    "license": item.get("license", "Open"),
                    "status": "downloaded_and_transcoded",
                })
            except Exception as exc:
                errors.append(f"{item['id']}: {exc}")

        return {
            "query": slot_or_query,
            "canonical_slot": canonical,
            "mode": mode,
            "vault_dir": vault_dir,
            "files": cached_files,
            "errors": errors,
        }


class RealFoleyFootstepRenderer:
    """
    纯真实麦克风实录底料驱动的脚步声渲染器（0 正弦波假拟音）：
    自动通过 OpenRealFoleyFetcher 拉取开源真实实录干声，再经 SoundForge v3.5
    <120Hz 低频单声道锁定 + >800Hz M/S 立体声展宽 + 短早反射与峰值安全母带管线输出。
    """

    SR = 48000

    @classmethod
    def _load_stereo_wav(cls, wav_path: str) -> np.ndarray:
        with wave.open(wav_path, "rb") as wf:
            ch = wf.getnchannels()
            n = wf.getnframes()
            x = np.frombuffer(wf.readframes(n), dtype=np.int16).reshape(-1, ch).astype(np.float64) / 32768.0
        if ch == 1:
            x = np.column_stack([x[:, 0], x[:, 0]])
        return x

    @classmethod
    def _hp(cls, stereo: np.ndarray, cutoff: float = 55.0) -> np.ndarray:
        sos = sp_signal.butter(2, cutoff / (cls.SR * 0.5), btype="highpass", output="sos")
        return np.column_stack([sp_signal.sosfilt(sos, stereo[:, 0]), sp_signal.sosfilt(sos, stereo[:, 1])])

    @classmethod
    def _lp(cls, stereo: np.ndarray, cutoff: float = 680.0) -> np.ndarray:
        sos = sp_signal.butter(2, cutoff / (cls.SR * 0.5), btype="lowpass", output="sos")
        return np.column_stack([sp_signal.sosfilt(sos, stereo[:, 0]), sp_signal.sosfilt(sos, stereo[:, 1])])

    @classmethod
    def _resample_pitch(cls, stereo: np.ndarray, rate: float) -> np.ndarray:
        """v4.5 高质量带限重采样（scipy.signal.resample），消除线性插值导致的高频衰减与混叠。"""
        n_in = len(stereo)
        n_out = max(16, int(round(n_in / max(0.25, min(4.0, rate)))))
        if n_out == n_in:
            return stereo.copy()
        return np.column_stack([
            sp_signal.resample(stereo[:, 0], n_out),
            sp_signal.resample(stereo[:, 1], n_out),
        ])

    @classmethod
    def _trim(cls, stereo: np.ndarray, thresh_db: float = -44.0, pad_ms: float = 12.0) -> np.ndarray:
        mono = np.max(np.abs(stereo), axis=1)
        idx = np.where(mono > (10.0 ** (thresh_db / 20.0)))[0]
        if len(idx) == 0:
            return stereo
        pad = int(pad_ms * 0.001 * cls.SR)
        out = stereo[max(0, idx[0] - pad):min(len(stereo), idx[-1] + pad)].copy()
        fi = min(int(0.004 * cls.SR), len(out) // 4)
        fo = min(int(0.020 * cls.SR), len(out) // 3)
        if fi > 1:
            out[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
        if fo > 1:
            out[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
        return out

    @classmethod
    def _mix(cls, buf: np.ndarray, clip: np.ndarray, start: int, pan: float = 0.0, gain: float = 1.0) -> None:
        n = len(clip)
        if start >= len(buf) or start + n <= 0:
            return
        s0, e0 = max(0, start), min(len(buf), start + n)
        c0 = s0 - start
        c1 = c0 + (e0 - s0)
        ang = (np.clip(pan, -1.0, 1.0) + 1.0) * 0.25 * np.pi
        buf[s0:e0, 0] += clip[c0:c1, 0] * (np.cos(ang) * np.sqrt(2.0) * gain)
        buf[s0:e0, 1] += clip[c0:c1, 1] * (np.sin(ang) * np.sqrt(2.0) * gain)

    @classmethod
    def _short_room(cls, stereo: np.ndarray, wet: float = 0.18, decay_s: float = 0.22, lp_hz: float = 3600.0, seed: int = 33) -> np.ndarray:
        rng = np.random.default_rng(seed)
        ir_len = int(max(0.15, decay_s * 3.0) * cls.SR)
        t = np.arange(ir_len) / cls.SR
        ir_l = rng.normal(0, 1, ir_len) * np.exp(-t / decay_s)
        ir_r = rng.normal(0, 1, ir_len) * np.exp(-t / decay_s)
        for d_ms, gl, gr in [(6.2, 0.65, 0.35), (12.8, 0.35, 0.58), (21.5, 0.26, 0.22), (33.0, 0.16, 0.20)]:
            i = int(d_ms * 0.001 * cls.SR)
            if i < ir_len:
                ir_l[i] += gl
                ir_r[i] += gr
        sos = sp_signal.butter(2, lp_hz / (cls.SR * 0.5), btype="lowpass", output="sos")
        ir_l = sp_signal.sosfilt(sos, ir_l)
        ir_r = sp_signal.sosfilt(sos, ir_r)
        norm = np.sqrt(np.sum(ir_l ** 2) + 1e-12)
        wl = sp_signal.fftconvolve(stereo[:, 0], ir_l / norm, mode="full")[:len(stereo)]
        wr = sp_signal.fftconvolve(stereo[:, 1], ir_r / norm, mode="full")[:len(stereo)]
        out = stereo.copy()
        out[:, 0] = stereo[:, 0] * (1.0 - wet * 0.30) + wl * wet
        out[:, 1] = stereo[:, 1] * (1.0 - wet * 0.30) + wr * wet
        return out

    @classmethod
    def render(
        cls,
        surface: str,
        output_wav: str,
        vault_dir: str,
        n_steps: int = 6,
        ms_width: Optional[float] = None,
        target_peak_db: float = -1.5,
    ) -> Dict[str, Any]:
        canonical = OpenRealFoleyFetcher.SURFACE_ALIASES.get(
            surface.strip().lower(),
            OpenRealFoleyFetcher.SURFACE_ALIASES.get(surface.strip(), surface.strip().lower()),
        )
        if canonical not in ("snow", "gravel", "wood_floor", "puddle"):
            raise ValueError(f"Unsupported surface '{surface}'. Supported: snow, gravel, wood_floor, puddle.")

        fetched = OpenRealFoleyFetcher.fetch_real_foley(canonical, vault_dir=vault_dir)
        by_id = {f["id"]: f["wav_path"] for f in fetched["files"]}
        if not by_id:
            raise RuntimeError(f"Failed to obtain real foley recordings for '{canonical}': {fetched.get('errors')}")

        rng = np.random.default_rng({"snow": 101, "gravel": 202, "wood_floor": 707, "puddle": 808}[canonical])
        default_widths = {"snow": 1.12, "gravel": 1.16, "wood_floor": 1.12, "puddle": 1.24}
        hp_map = {"snow": 60.0, "gravel": 65.0, "wood_floor": 45.0, "puddle": 55.0}
        width = float(ms_width if ms_width is not None else default_widths[canonical])

        if canonical == "snow":
            x = cls._load_stereo_wav(by_id["snow_walk_real"])
            dur_s = min(len(x) / cls.SR - 1.5, max(2.2, n_steps * 0.8))
            buf = x[int(1.50 * cls.SR):int((1.50 + dur_s) * cls.SR)].copy()
        elif canonical == "gravel":
            key = "gravel_walk_gs" if "gravel_walk_gs" in by_id else next(iter(by_id))
            x = cls._load_stereo_wav(by_id[key])
            dur_s = min(len(x) / cls.SR - 0.35, max(2.2, n_steps * 0.8))
            buf = x[int(0.35 * cls.SR):int((0.35 + dur_s) * cls.SR)].copy()
        elif canonical == "wood_floor":
            steps_pool = [cls._trim(cls._load_stereo_wav(by_id[k])) for k in ("wood_step_1", "wood_step_2", "wood_step_hard") if k in by_id]
            creaks = [cls._trim(cls._load_stereo_wav(by_id[k]), -40.0) for k in ("wood_creak_1", "wood_creak_2") if k in by_id]
            buf = np.zeros((int((0.75 + n_steps * 0.56) * cls.SR), 2), dtype=np.float64)
            t = 0.22
            for i in range(n_steps):
                side = -1.0 if i % 2 == 0 else 1.0
                pan = side * rng.uniform(0.08, 0.15)
                vel = rng.uniform(0.86, 1.05)
                cls._mix(buf, cls._resample_pitch(steps_pool[i % len(steps_pool)], rng.uniform(0.94, 1.05)), int(t * cls.SR), pan=pan, gain=vel)
                cls._mix(buf, cls._resample_pitch(steps_pool[(i + 1) % len(steps_pool)], rng.uniform(1.03, 1.14)), int((t + rng.uniform(0.068, 0.086)) * cls.SR), pan=pan + side * 0.02, gain=vel * 0.42)
                if creaks and i in (1, max(2, n_steps - 2)):
                    cls._mix(buf, cls._resample_pitch(creaks[i % len(creaks)], rng.uniform(0.95, 1.06)), int((t + 0.04) * cls.SR), pan=pan, gain=vel * 0.24)
                t += rng.uniform(0.51, 0.56)
            buf = cls._short_room(buf, wet=0.20, decay_s=0.24, lp_hz=3600.0, seed=33)
        else:  # puddle
            sp_full = cls._load_stereo_wav(by_id["water_splash_real"])
            sp1 = cls._trim(sp_full[int(0.20 * cls.SR):int(0.95 * cls.SR)], -44.0, 15.0)
            sp2 = cls._trim(sp_full[int(1.15 * cls.SR):int(2.10 * cls.SR)], -46.0, 15.0)
            splashes = [sp1 / (np.max(np.abs(sp1)) + 1e-12), sp2 / (np.max(np.abs(sp2)) + 1e-12)]
            drop = cls._trim(cls._load_stereo_wav(by_id["water_drop_real"])[:int(0.35 * cls.SR)], -45.0, 8.0)
            drop = drop / (np.max(np.abs(drop)) + 1e-12)
            sole = cls._lp(cls._trim(cls._load_stereo_wav(by_id["concrete_step_kenney"])), 680.0)
            sole = sole / (np.max(np.abs(sole)) + 1e-12)
            buf = np.zeros((int((0.80 + n_steps * 0.59) * cls.SR), 2), dtype=np.float64)
            t = 0.20
            for i in range(n_steps):
                side = -1.0 if i % 2 == 0 else 1.0
                pan = side * rng.uniform(0.08, 0.16)
                vel = rng.uniform(0.85, 1.06)
                cls._mix(buf, cls._resample_pitch(sole, rng.uniform(0.90, 1.08)), int(t * cls.SR), pan=pan, gain=vel * 0.48)
                cls._mix(buf, cls._resample_pitch(splashes[i % 2], rng.uniform(0.88, 1.18)), int((t + 0.008) * cls.SR), pan=pan, gain=vel * 0.95)
                for _ in range(int(rng.integers(2, 4))):
                    cls._mix(buf, cls._resample_pitch(drop, rng.uniform(0.85, 1.45)), int((t + rng.uniform(0.10, 0.28)) * cls.SR), pan=pan + rng.uniform(-0.35, 0.35), gain=vel * rng.uniform(0.14, 0.26))
                t += rng.uniform(0.54, 0.60)
            buf = cls._short_room(buf, wet=0.10, decay_s=0.18, lp_hz=4800.0, seed=44)

        # v4.5 3-Layer Micro-Foley: subtly blend real cloth movement (-22 dB) along walking cadence
        try:
            ui_cache = OpenRealFoleyFetcher.fetch_real_foley("ui_kit", vault_dir=vault_dir)
            cloth_path = next((f["wav_path"] for f in ui_cache.get("files", []) if f["id"] == "ui_cloth_1"), None)
            if cloth_path and os.path.isfile(cloth_path):
                cloth_raw = cls._trim(cls._load_stereo_wav(cloth_path), -42.0, 8.0)
                cloth_raw = cloth_raw / (np.max(np.abs(cloth_raw)) + 1e-12)
                buf_rms = float(np.sqrt(np.mean(buf ** 2) + 1e-12))
                c_rng = np.random.default_rng(909)
                t_c = 0.24
                while t_c < (len(buf) / cls.SR) - 0.35:
                    c_clip = cls._resample_pitch(cloth_raw[: min(len(cloth_raw), int(0.16 * cls.SR))], c_rng.uniform(0.92, 1.12))
                    cls._mix(buf, c_clip, int(t_c * cls.SR), pan=c_rng.uniform(-0.18, 0.18), gain=buf_rms * 0.22)
                    t_c += c_rng.uniform(0.52, 0.62)
        except Exception:
            pass

        # SoundForge v4.5 AAA Studio Chain: HPF -> Sculpting EQ + Transient Shaper + Analog Sat -> <120Hz mono + >800Hz M/S
        proc = cls._hp(buf, cutoff=hp_map[canonical])
        proc = StudioAAAMasteringChain.process(proc, sr=cls.SR, profile="footstep")
        proc = CinematicMasteringFX.mono_sub_and_ms_widen(proc, cls.SR, stereo_width=width)
        fi, fo = int(0.03 * cls.SR), int(0.12 * cls.SR)
        proc[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
        proc[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
        peak = np.max(np.abs(proc)) + 1e-12
        proc = proc * ((10.0 ** (target_peak_db / 20.0)) / peak)

        os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
        pcm = np.clip(np.round(proc * 32767.0), -32768, 32767).astype(np.int16)
        with wave.open(output_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(cls.SR)
            wf.writeframes(pcm.tobytes())

        mono = 0.5 * (proc[:, 0] + proc[:, 1])
        return {
            "surface": canonical,
            "output_wav": output_wav,
            "source_type": "real_open_microphone_recording",
            "sources_used": [f["id"] for f in fetched["files"]],
            "duration_s": round(len(proc) / cls.SR, 2),
            "peak_dbtp": round(float(20.0 * np.log10(np.max(np.abs(proc)) + 1e-12)), 2),
            "rms_dbfs": round(float(20.0 * np.log10(np.sqrt(np.mean(mono ** 2) + 1e-12))), 2),
            "ms_stereo_width": width,
            "clipping_samples": int(np.sum(np.abs(proc) >= 0.999)),
        }




# =============================================================================
# v4.0 Game-Ready Real-Foley Engine:
#   - Expanded CC0 Open Real Foley Registry (Doors / UI / Pickups / 6 Surfaces)
#   - <5ms Zero-Crossing Trim + Round-Robin One-Shot Slicer + SNR Noise Gate
#   - Cohesive 7-Piece UI Sound Kit + Real Door Renderer + Unified Semantic Router
# =============================================================================

# Extend OpenRealFoleyFetcher with verified CC0 studio/field recordings
OpenRealFoleyFetcher.CURATED_OPEN_REAL_FOLEY.update({
    "concrete": [
        {
            "id": "concrete_step_kenney",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/footstep-concrete.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "wood_step_hard",
            "ext": ".ogg",
            "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/footstep04.ogg",
            "license": "Kenney.nl CC0",
        },
    ],
    "carpet": [
        {
            "id": "carpet_step_kenney",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/footstep-carpet.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "carpet_step_rpg",
            "ext": ".ogg",
            "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/footstep00.ogg",
            "license": "Kenney.nl CC0",
        },
    ],
    "door": [
        {
            "id": "door_creak_real",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/door-creak.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "door_close_1",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/door-close-1.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "door_close_2",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/door-close-2.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "metal_latch_real",
            "ext": ".ogg",
            "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/metalClick.ogg",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "wood_creak_1",
            "ext": ".ogg",
            "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/creak1.ogg",
            "license": "Kenney.nl CC0",
        },
    ],
    "ui_kit": [
        {
            "id": "ui_card_1",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/card-place-1.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_card_2",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/card-place-2.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_card_fan",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/card-fan.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_book_flip",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/book-flip.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_book_place",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/book-place.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_glass_clink",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/glass-clink.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_bell_ding",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/bell-ding.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_metal_click",
            "ext": ".ogg",
            "url": "https://raw.githubusercontent.com/pablostanley/vackrooms/main/public/audio/kenney-rpg/metalClick.ogg",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_cloth_1",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/cloth-1.wav",
            "license": "Kenney.nl CC0",
        },
        {
            "id": "ui_coin_drop",
            "ext": ".wav",
            "url": "https://raw.githubusercontent.com/receptron/jinglescript/main/samples/sfx/coin-drop.wav",
            "license": "Kenney.nl CC0",
        },
    ],
})

OpenRealFoleyFetcher.SURFACE_ALIASES.update({
    "concrete": "concrete",
    "stone": "concrete",
    "石板": "concrete",
    "水泥": "concrete",
    "carpet": "carpet",
    "grass": "carpet",
    "地毯": "carpet",
    "草地": "carpet",
    "door": "door",
    "门": "door",
    "开门": "door",
    "关门": "door",
    "ui": "ui_kit",
    "ui_kit": "ui_kit",
    "界面": "ui_kit",
    "按钮": "ui_kit",
})




# =============================================================================
# v4.5 Studio AAA Polish Chain:
#   - Dual-Envelope Transient Shaper
#   - RBJ Parametric Studio Sculpting EQ (Mud Cut + De-Harsh + Weight + Air)
#   - Parallel Subtle Analog Saturation
# =============================================================================
class StudioAAAMasteringChain:
    """专业拟音棚母带塑形链：瞬态塑形 + 棚录塑形均衡 + 轻度并联模拟饱和。"""

    @staticmethod
    def _biquad_peaking(sr: int, f0: float, gain_db: float, q: float = 1.2):
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * f0 / sr
        alpha = np.sin(w0) / (2.0 * q)
        cos_w0 = np.cos(w0)
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A
        return np.array([b0 / a0, b1 / a0, b2 / a0]), np.array([1.0, a1 / a0, a2 / a0])

    @staticmethod
    def _biquad_highshelf(sr: int, f0: float, gain_db: float, slope: float = 0.85):
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * f0 / sr
        cos_w0 = np.cos(w0)
        sin_w0 = np.sin(w0)
        alpha = sin_w0 / 2.0 * np.sqrt((A + 1.0 / A) * (1.0 / slope - 1.0) + 2.0)
        sq = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
        return np.array([b0 / a0, b1 / a0, b2 / a0]), np.array([1.0, a1 / a0, a2 / a0])

    @classmethod
    def _apply_biquad(cls, stereo: np.ndarray, b: np.ndarray, a: np.ndarray) -> np.ndarray:
        return np.column_stack([
            sp_signal.lfilter(b, a, stereo[:, 0]),
            sp_signal.lfilter(b, a, stereo[:, 1]),
        ])

    @classmethod
    def transient_shaper(
        cls,
        stereo: np.ndarray,
        sr: int = 48000,
        attack_db: float = 2.8,
        sustain_db: float = -1.0,
    ) -> np.ndarray:
        """
        双包络瞬态塑形：快包络(2.5ms)与慢包络(24ms)差值精准识别起音瞬间，
        推高触地/门锁/点击瞬态同时收紧拖沓尾音。
        """
        mono_abs = np.max(np.abs(stereo), axis=1)
        # Fast & slow one-pole envelope followers via vectorized IIR lfilter
        a_fast = np.exp(-1.0 / (0.0025 * sr))
        a_slow = np.exp(-1.0 / (0.024 * sr))
        env_fast = sp_signal.lfilter([1.0 - a_fast], [1.0, -a_fast], mono_abs)
        env_slow = sp_signal.lfilter([1.0 - a_slow], [1.0, -a_slow], mono_abs)

        diff = env_fast - env_slow
        norm = env_slow + 1e-5
        # Positive ratio = transient attack; negative ratio = sustain tail
        att_amt = np.clip(diff / norm, 0.0, 1.5)
        sus_amt = np.clip(-diff / norm, 0.0, 1.0)

        gain_db = att_amt * attack_db + sus_amt * sustain_db
        gain_db = np.clip(gain_db, -4.5, 5.0)
        # Smooth gain curve slightly (1.5ms) to avoid zipper artifacts
        a_sm = np.exp(-1.0 / (0.0015 * sr))
        gain_db = sp_signal.lfilter([1.0 - a_sm], [1.0, -a_sm], gain_db)
        gain_lin = 10.0 ** (gain_db / 20.0)
        return stereo * gain_lin[:, None]

    @classmethod
    def studio_sculpting_eq(cls, stereo: np.ndarray, sr: int = 48000, profile: str = "footstep") -> np.ndarray:
        """跨开源素材统一棚录塑形 EQ：去箱体浑浊 + 柔化刺耳频段 + 补重量与空气感。"""
        out = stereo.copy()
        if profile == "door":
            bands = [
                ("peak", 115.0, +2.4, 1.0),   # Wood frame physical weight
                ("peak", 320.0, -2.6, 1.3),   # Cut boxy mud
                ("peak", 4200.0, -1.6, 1.8),  # Tame harsh creak peak
                ("shelf", 9500.0, +1.5, 0.85),# Crisp latch air
            ]
        elif profile == "ui":
            bands = [
                ("peak", 260.0, -2.0, 1.2),   # Clean low-mid
                ("peak", 2400.0, +1.4, 1.4),  # Tactile presence
                ("peak", 4600.0, -1.2, 2.0),  # Smooth brittle edge
                ("shelf", 10500.0, +2.0, 0.85),# Glassy micro-air
            ]
        else:  # footstep
            bands = [
                ("peak", 125.0, +1.8, 1.1),   # Boot sole weight
                ("peak", 310.0, -2.4, 1.3),   # Cut outdoor/room mud
                ("peak", 4100.0, -1.5, 1.8),  # Tame mic grit
                ("shelf", 10000.0, +1.8, 0.85),# Frost / gravel / droplet air
            ]

        for btype, f0, gdb, q in bands:
            if btype == "peak":
                b, a = cls._biquad_peaking(sr, f0, gdb, q)
            else:
                b, a = cls._biquad_highshelf(sr, f0, gdb, q)
            out = cls._apply_biquad(out, b, a)
        return out

    @classmethod
    def analog_warm_saturate(cls, stereo: np.ndarray, drive: float = 1.65, wet: float = 0.22) -> np.ndarray:
        """并联轻度模拟电子管/磁带饱和（引入微量偶次/奇次谐波，提升实体厚度）。"""
        peak = float(np.max(np.abs(stereo)) + 1e-12)
        normed = stereo / peak
        # Subtle asymmetric soft clip (introduces gentle 2nd harmonic warmth)
        driven = normed * drive
        sat = np.tanh(driven + 0.08 * (driven ** 2)) - np.tanh(0.08 * (0.0 ** 2))
        sat = sat / (np.max(np.abs(sat)) + 1e-12) * peak
        return stereo * (1.0 - wet) + sat * wet

    @classmethod
    def process(cls, stereo: np.ndarray, sr: int = 48000, profile: str = "footstep") -> np.ndarray:
        cfg = {
            "door":     (3.2, -1.2, 1.75, 0.24),
            "ui":       (3.6, -1.6, 1.45, 0.16),
            "footstep": (2.6, -0.9, 1.60, 0.20),
        }.get(profile, (2.6, -0.9, 1.60, 0.20))
        att_db, sus_db, drive, sat_wet = cfg
        out = cls.studio_sculpting_eq(stereo, sr=sr, profile=profile)
        out = cls.transient_shaper(out, sr=sr, attack_db=att_db, sustain_db=sus_db)
        out = cls.analog_warm_saturate(out, drive=drive, wet=sat_wet)
        return out


class GameAudioPostProcessor:
    """
    游戏音频专用后处理与质检门禁：
    1. <5ms 零交叉瞬态切头（保证点击/脚步/开门零延迟手感）
    2. SNR 信噪比检测与轻度底噪门限清理（防止野外实录嘶嘶底噪）
    3. 长实录自动瞬态切片 -> 游戏引擎 Round-Robin 单发变体包
    4. 标准 sound_bank_manifest.json 导出
    """

    SR = 48000

    @classmethod
    def measure_snr_db(cls, stereo: np.ndarray) -> float:
        mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
        win = int(0.02 * cls.SR)
        if len(mono) < win * 3:
            return 35.0
        frames = mono[: (len(mono) // win) * win].reshape(-1, win)
        rms_per_frame = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
        noise_floor = np.percentile(rms_per_frame, 15)
        sig_peak = np.percentile(rms_per_frame, 95)
        return float(20.0 * np.log10((sig_peak + 1e-12) / (noise_floor + 1e-12)))

    @classmethod
    def gentle_noise_gate(cls, stereo: np.ndarray, floor_thresh_db: float = -42.0, atten_db: float = -12.0) -> np.ndarray:
        """Gentle smooth downward expander for noisy field recordings (never hard-chops)."""
        mono = np.max(np.abs(stereo), axis=1)
        win = int(0.015 * cls.SR)
        kernel = np.ones(win) / win
        env = np.convolve(mono, kernel, mode="same")
        thresh = 10.0 ** (floor_thresh_db / 20.0)
        atten = 10.0 ** (atten_db / 20.0)
        ratio = np.clip(env / (thresh + 1e-12), 0.0, 1.0)
        gain = atten + (1.0 - atten) * (ratio ** 1.5)
        return stereo * gain[:, None]

    @classmethod
    def zero_crossing_trim(
        cls,
        stereo: np.ndarray,
        start_thresh_db: float = -34.0,
        end_thresh_db: float = -46.0,
        max_lead_ms: float = 2.5,
        tail_pad_ms: float = 22.0,
    ) -> Tuple[np.ndarray, float]:
        """Trim leading silence to <5ms and align start to nearest zero crossing."""
        mono = np.max(np.abs(stereo), axis=1)
        peak = float(np.max(mono) + 1e-12)
        s_thresh = peak * (10.0 ** (start_thresh_db / 20.0))
        e_thresh = peak * (10.0 ** (end_thresh_db / 20.0))
        s_idx = np.where(mono >= s_thresh)[0]
        e_idx = np.where(mono >= e_thresh)[0]
        if len(s_idx) == 0:
            return stereo, 0.0
        lead_samples = int(max_lead_ms * 0.001 * cls.SR)
        raw_start = max(0, int(s_idx[0]) - lead_samples)
        # Snap backward slightly to nearest zero crossing in left channel
        search_lo = max(0, raw_start - int(0.002 * cls.SR))
        zc = np.where(np.diff(np.signbit(stereo[search_lo: raw_start + 1, 0])))[0]
        start = search_lo + int(zc[-1]) if len(zc) > 0 else raw_start
        end = min(len(stereo), int(e_idx[-1]) + int(tail_pad_ms * 0.001 * cls.SR))
        out = stereo[start:end].copy()
        fi = min(int(0.0015 * cls.SR), max(2, len(out) // 16))
        fo = min(int(0.015 * cls.SR), max(2, len(out) // 5))
        out[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
        out[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
        lead_ms = round(max(0.0, (int(s_idx[0]) - start) / cls.SR * 1000.0), 2)
        return out, lead_ms

    @classmethod
    def slice_oneshot_variants(
        cls,
        stereo: np.ndarray,
        max_variants: int = 5,
        min_gap_s: float = 0.36,
        clip_dur_s: float = 0.38,
    ) -> List[np.ndarray]:
        """Auto-detect real transient peaks in a continuous field recording and slice One-Shot variants."""
        mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
        win = int(0.025 * cls.SR)
        env = np.sqrt(np.convolve(mono ** 2, np.ones(win) / win, mode="same") + 1e-12)
        min_dist = int(min_gap_s * cls.SR)
        prominence = float(np.percentile(env, 82) * 0.45)
        peaks, props = sp_signal.find_peaks(env, distance=min_dist, prominence=prominence)
        if len(peaks) == 0:
            return [stereo[: min(len(stereo), int(clip_dur_s * cls.SR))]]
        # Sort by prominence descending, pick top max_variants, then restore chronological order
        order = np.argsort(props["prominences"])[::-1][:max_variants]
        chosen = sorted(peaks[order])
        variants: List[np.ndarray] = []
        pre = int(0.045 * cls.SR)
        post = int(clip_dur_s * cls.SR)
        for p in chosen:
            s0 = max(0, int(p) - pre)
            s1 = min(len(stereo), int(p) + post)
            seg, _ = cls.zero_crossing_trim(stereo[s0:s1], start_thresh_db=-26.0, end_thresh_db=-42.0, max_lead_ms=2.0)
            if len(seg) > int(0.06 * cls.SR):
                variants.append(seg)
        return variants

    @classmethod
    def master_and_save_game_wav(
        cls,
        stereo: np.ndarray,
        output_wav: str,
        hp_hz: float = 45.0,
        ms_width: float = 1.14,
        target_peak_db: float = -1.5,
        trim_lead: bool = True,
        profile: str = "footstep",
    ) -> Dict[str, Any]:
        proc = RealFoleyFootstepRenderer._hp(stereo, cutoff=hp_hz)
        snr_before = cls.measure_snr_db(proc)
        denoised = False
        if snr_before < 22.0 and len(proc) > int(0.5 * cls.SR):
            proc = cls.gentle_noise_gate(proc, floor_thresh_db=-40.0, atten_db=-10.0)
            denoised = True
        # v4.5 AAA Studio Chain: Sculpting EQ -> Transient Shaper -> Analog Warm Saturation
        proc = StudioAAAMasteringChain.process(proc, sr=cls.SR, profile=profile)
        proc = CinematicMasteringFX.mono_sub_and_ms_widen(proc, cls.SR, stereo_width=ms_width)
        lead_ms = 0.0
        if trim_lead:
            proc, lead_ms = cls.zero_crossing_trim(proc, max_lead_ms=2.5)
        else:
            fi, fo = min(int(0.025 * cls.SR), len(proc) // 8), min(int(0.10 * cls.SR), len(proc) // 4)
            if fi > 1:
                proc[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
            if fo > 1:
                proc[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
        peak = np.max(np.abs(proc)) + 1e-12
        proc = proc * ((10.0 ** (target_peak_db / 20.0)) / peak)

        os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
        pcm = np.clip(np.round(proc * 32767.0), -32768, 32767).astype(np.int16)
        with wave.open(output_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(cls.SR)
            wf.writeframes(pcm.tobytes())

        mono = 0.5 * (proc[:, 0] + proc[:, 1])
        return {
            "output_wav": output_wav,
            "duration_s": round(len(proc) / cls.SR, 3),
            "lead_silence_ms": lead_ms,
            "snr_db": round(snr_before, 1),
            "auto_denoised": denoised,
            "peak_dbtp": round(float(20.0 * np.log10(np.max(np.abs(proc)) + 1e-12)), 2),
            "rms_dbfs": round(float(20.0 * np.log10(np.sqrt(np.mean(mono ** 2) + 1e-12))), 2),
            "clipping_samples": int(np.sum(np.abs(proc) >= 0.999)),
        }


class GameInteractionRenderer:
    """
    真实录音驱动的游戏高频交互渲染器：
    - 门与机关（wood/heavy door open, close, creak）
    - 统一音色家族 7 件套 UI 音效包（hover/click/confirm/cancel/panel_open/panel_close/error）
    - 游戏引擎 Round-Robin 单发脚步切片包（6 种地面）
    """

    SR = 48000

    @classmethod
    def render_door(
        cls,
        action: str,
        output_wav: str,
        vault_dir: str,
        material: str = "wood",
    ) -> Dict[str, Any]:
        fetched = OpenRealFoleyFetcher.fetch_real_foley("door", vault_dir=vault_dir)
        by_id = {f["id"]: f["wav_path"] for f in fetched["files"]}
        if not by_id:
            raise RuntimeError(f"No real door recordings available: {fetched.get('errors')}")

        any_wav = next(iter(by_id.values()))
        latch = RealFoleyFootstepRenderer._trim(RealFoleyFootstepRenderer._load_stereo_wav(by_id.get("metal_latch_real", any_wav)), -42.0)
        creak = RealFoleyFootstepRenderer._trim(RealFoleyFootstepRenderer._load_stereo_wav(by_id.get("door_creak_real") or by_id.get("wood_creak_1") or any_wav), -42.0)
        close1 = RealFoleyFootstepRenderer._trim(RealFoleyFootstepRenderer._load_stereo_wav(by_id.get("door_close_1") or by_id.get("door_close_2") or any_wav), -42.0)
        close2 = RealFoleyFootstepRenderer._trim(RealFoleyFootstepRenderer._load_stereo_wav(by_id.get("door_close_2") or by_id.get("door_close_1") or any_wav), -42.0)

        pitch_scale = 0.80 if material in ("heavy", "iron", "stone", "铁", "重") else 1.0
        act = action.strip().lower()
        buf = np.zeros((int(1.65 * cls.SR), 2), dtype=np.float64)

        if act in ("open", "开门", "推开"):
            # Latch click -> door creak swing open
            RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(latch, 1.02 * pitch_scale), int(0.01 * cls.SR), pan=-0.06, gain=0.95)
            RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(creak, 1.04 * pitch_scale), int(0.11 * cls.SR), pan=0.05, gain=0.88)
            sources = ["metal_latch_real", "door_creak_real"]
        elif act in ("close", "关门", "合上"):
            RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(close1, 0.98 * pitch_scale), int(0.01 * cls.SR), pan=0.0, gain=1.0)
            RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(latch, 0.94 * pitch_scale), int(0.065 * cls.SR), pan=0.04, gain=0.55)
            sources = ["door_close_1", "metal_latch_real"]
        else:  # creak
            RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(creak, 0.96 * pitch_scale), int(0.01 * cls.SR), pan=0.0, gain=1.0)
            sources = ["door_creak_real"]

        buf = RealFoleyFootstepRenderer._short_room(buf, wet=0.18, decay_s=0.26, lp_hz=3800.0, seed=55)
        metrics = GameAudioPostProcessor.master_and_save_game_wav(
            buf, output_wav, hp_hz=40.0, ms_width=1.18, target_peak_db=-1.5, trim_lead=True, profile="door"
        )
        metrics.update({
            "event_type": f"door_{act}",
            "material": material,
            "source_type": "real_open_microphone_recording",
            "sources_used": sources,
        })
        return metrics

    @classmethod
    def render_ui_sound_kit(
        cls,
        output_dir: str,
        vault_dir: str,
        style: str = "minimal_glass_wood",
        events: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        fetched = OpenRealFoleyFetcher.fetch_real_foley("ui_kit", vault_dir=vault_dir)
        by_id = {f["id"]: f["wav_path"] for f in fetched["files"]}
        if not by_id:
            raise RuntimeError(f"No real UI recordings available: {fetched.get('errors')}")

        def load_t(k: str) -> np.ndarray:
            x = RealFoleyFootstepRenderer._trim(RealFoleyFootstepRenderer._load_stereo_wav(by_id[k]), -44.0, 6.0)
            return x / (np.max(np.abs(x)) + 1e-12)

        card1 = load_t("ui_card_1")
        card2 = load_t("ui_card_2")
        card_fan = load_t("ui_card_fan")
        book_flip = load_t("ui_book_flip")
        book_place = load_t("ui_book_place")
        glass = load_t("ui_glass_clink")
        bell = load_t("ui_bell_ding")
        mclick = load_t("ui_metal_click")
        cloth = load_t("ui_cloth_1")

        # Cohesive pitch & brightness anchor per style family
        style_pitch = {
            "minimal_glass_wood": 1.18,
            "scifi_tactile": 1.38,
            "fantasy_parchment": 0.96,
        }.get(style, 1.18)

        all_events = events or ["hover", "click", "confirm", "cancel", "panel_open", "panel_close", "error"]
        kit_results: Dict[str, Any] = {}

        for ev in all_events:
            buf = np.zeros((int(0.55 * cls.SR), 2), dtype=np.float64)
            if ev == "hover":
                # Subtle soft tactile brush/tick (-6 dB relative feel)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(card2, 1.45 * style_pitch), 0, pan=0.0, gain=0.65)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(glass[: int(0.05 * cls.SR)], 1.65 * style_pitch), int(0.003 * cls.SR), pan=0.05, gain=0.22)
                peak_db = -6.0
                srcs = ["ui_card_2", "ui_glass_clink"]
            elif ev == "click":
                # Crisp primary wood/glass mechanical tap
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(mclick, 1.25 * style_pitch), 0, pan=0.0, gain=0.82)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(card1, 1.30 * style_pitch), int(0.002 * cls.SR), pan=0.0, gain=0.55)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(glass[: int(0.07 * cls.SR)], 1.45 * style_pitch), int(0.004 * cls.SR), pan=0.04, gain=0.36)
                peak_db = -2.0
                srcs = ["ui_metal_click", "ui_card_1", "ui_glass_clink"]
            elif ev == "confirm":
                # Tactile click + warm ascending harmonic glass/bell chime
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(mclick, 1.20 * style_pitch), 0, pan=-0.04, gain=0.72)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(glass[: int(0.14 * cls.SR)], 1.15 * style_pitch), int(0.010 * cls.SR), pan=0.04, gain=0.55)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(bell[: int(0.24 * cls.SR)], 1.498 * style_pitch), int(0.052 * cls.SR), pan=0.08, gain=0.34)
                peak_db = -1.8
                srcs = ["ui_metal_click", "ui_glass_clink", "ui_bell_ding"]
            elif ev == "cancel":
                # Soft descending closure thud
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(card1, 0.92 * style_pitch), 0, pan=0.0, gain=0.78)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(book_place[: int(0.14 * cls.SR)], 0.85 * style_pitch), int(0.025 * cls.SR), pan=-0.04, gain=0.62)
                peak_db = -2.5
                srcs = ["ui_card_1", "ui_book_place"]
            elif ev == "panel_open":
                # Airy page/card fan swoosh + light crystalline settle
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(book_flip, 1.12 * style_pitch), 0, pan=-0.08, gain=0.85)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(card_fan[: int(0.26 * cls.SR)], 1.18 * style_pitch), int(0.018 * cls.SR), pan=0.10, gain=0.52)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(glass[: int(0.09 * cls.SR)], 1.35 * style_pitch), int(0.085 * cls.SR), pan=0.06, gain=0.26)
                peak_db = -2.0
                srcs = ["ui_book_flip", "ui_card_fan", "ui_glass_clink"]
            elif ev == "panel_close":
                # Symmetric quick fold + soft settle
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(cloth[: int(0.18 * cls.SR)], 1.15 * style_pitch), 0, pan=0.06, gain=0.65)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(book_place, 1.05 * style_pitch), int(0.045 * cls.SR), pan=-0.04, gain=0.88)
                peak_db = -2.2
                srcs = ["ui_cloth_1", "ui_book_place"]
            else:  # error
                # Crisp double muted knock
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(book_place[: int(0.12 * cls.SR)], 0.78 * style_pitch), 0, pan=-0.06, gain=0.90)
                RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(book_place[: int(0.12 * cls.SR)], 0.70 * style_pitch), int(0.095 * cls.SR), pan=0.06, gain=0.82)
                peak_db = -2.0
                srcs = ["ui_book_place"]

            out_wav = os.path.join(output_dir, f"ui_{style}_{ev}.wav")
            m = GameAudioPostProcessor.master_and_save_game_wav(
                buf, out_wav, hp_hz=80.0, ms_width=1.10, target_peak_db=peak_db, trim_lead=True, profile="ui"
            )
            m["source_type"] = "real_open_microphone_recording"
            m["sources_used"] = srcs
            kit_results[ev] = m

        return {
            "style": style,
            "output_dir": output_dir,
            "source_type": "real_open_microphone_recording",
            "events": kit_results,
        }

    @classmethod
    def render_footstep_oneshot_pack(
        cls,
        surface: str,
        output_dir: str,
        vault_dir: str,
        n_variants: int = 5,
    ) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        canonical = OpenRealFoleyFetcher.SURFACE_ALIASES.get(
            surface.strip().lower(),
            OpenRealFoleyFetcher.SURFACE_ALIASES.get(surface.strip(), surface.strip().lower()),
        )
        fetched = OpenRealFoleyFetcher.fetch_real_foley(canonical, vault_dir=vault_dir)
        by_id = {f["id"]: f["wav_path"] for f in fetched["files"]}
        if not by_id:
            raise RuntimeError(f"No real footstep samples for '{canonical}'")

        rng = np.random.default_rng(abs(hash(canonical)) % (2 ** 31))
        clips: List[np.ndarray] = []

        if canonical in ("snow", "gravel"):
            src_key = "snow_walk_real" if canonical == "snow" else ("gravel_walk_gs" if "gravel_walk_gs" in by_id else next(iter(by_id)))
            full = RealFoleyFootstepRenderer._load_stereo_wav(by_id[src_key])
            clips = GameAudioPostProcessor.slice_oneshot_variants(full, max_variants=n_variants)
        else:
            # Build n_variants unique pitch/micro-layered real single steps
            base_keys = list(by_id.keys())
            for i in range(n_variants):
                if canonical == "puddle":
                    sp_full = RealFoleyFootstepRenderer._load_stereo_wav(by_id["water_splash_real"])
                    sp = RealFoleyFootstepRenderer._trim(
                        sp_full[int((0.20 if i % 2 == 0 else 1.15) * cls.SR): int((0.92 if i % 2 == 0 else 2.05) * cls.SR)],
                        -44.0,
                        10.0,
                    )
                    sole = RealFoleyFootstepRenderer._lp(RealFoleyFootstepRenderer._trim(RealFoleyFootstepRenderer._load_stereo_wav(by_id["concrete_step_kenney"])), 680.0)
                    buf = np.zeros((int(0.65 * cls.SR), 2), dtype=np.float64)
                    RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(sole / (np.max(np.abs(sole)) + 1e-12), rng.uniform(0.92, 1.08)), 0, gain=0.48)
                    RealFoleyFootstepRenderer._mix(buf, RealFoleyFootstepRenderer._resample_pitch(sp / (np.max(np.abs(sp)) + 1e-12), rng.uniform(0.90, 1.15)), int(0.008 * cls.SR), gain=0.95)
                    clips.append(buf)
                else:
                    src = RealFoleyFootstepRenderer._trim(RealFoleyFootstepRenderer._load_stereo_wav(by_id[base_keys[i % len(base_keys)]]))
                    clips.append(RealFoleyFootstepRenderer._resample_pitch(src, rng.uniform(0.93, 1.07)))

        files_meta: List[Dict[str, Any]] = []
        for idx, clip in enumerate(clips, 1):
            out_wav = os.path.join(output_dir, f"step_{canonical}_{idx:02d}.wav")
            m = GameAudioPostProcessor.master_and_save_game_wav(
                clip, out_wav, hp_hz=50.0, ms_width=1.14, target_peak_db=-1.8, trim_lead=True
            )
            files_meta.append(m)

        return {
            "surface": canonical,
            "mode": "oneshot_round_robin_pack",
            "source_type": "real_open_microphone_recording",
            "sources_used": list(by_id.keys()),
            "variants": files_meta,
        }


class AutoGameSFXRouter:
    """
    统一语义总入口：输入自然语言游戏音效需求列表（中/英文），
    自动意图分类 -> 拉取真实 CC0 录音 -> 渲染 WAV / One-Shot 变体包 -> 导出 sound_bank_manifest.json。
    """

    @classmethod
    def route_and_render(
        cls,
        requests: List[str],
        output_dir: str,
        vault_dir: str,
        ui_style: str = "minimal_glass_wood",
    ) -> Dict[str, Any]:
        os.makedirs(output_dir, exist_ok=True)
        manifest_entries: List[Dict[str, Any]] = []
        outputs: List[Dict[str, Any]] = []

        for idx, raw_req in enumerate(requests, 1):
            q = raw_req.strip()
            ql = q.lower()
            is_oneshot = any(k in ql for k in ["单步", "变体", "oneshot", "one-shot", "round-robin", "切片"])

            # 1. Door intent
            if any(k in ql for k in ["开门", "关门", "木门", "铁门", "door"]):
                action = "close" if any(k in ql for k in ["关门", "合上", "close"]) else ("creak" if "吱呀" in ql or "creak" in ql else "open")
                mat = "heavy" if any(k in ql for k in ["铁", "重", "石", "heavy", "iron"]) else "wood"
                out_wav = os.path.join(output_dir, f"{idx:02d}_door_{mat}_{action}.wav")
                res = GameInteractionRenderer.render_door(action=action, output_wav=out_wav, vault_dir=vault_dir, material=mat)
                outputs.append({"request": q, "category": "door", "result": res})
                manifest_entries.append({
                    "event_name": f"sfx_door_{mat}_{action}",
                    "files": [os.path.basename(out_wav)],
                    "round_robin": False,
                    "pitch_range": [0.96, 1.04],
                    "source_type": res["source_type"],
                    "lead_silence_ms": res["lead_silence_ms"],
                })
                continue

            # 2. UI intent
            if any(k in ql for k in ["界面", "背包", "菜单", "按钮", "悬停", "点击", "确认", "取消", "报错", "ui", "button", "panel", "hover", "click"]):
                ev_list: List[str] = []
                if any(k in ql for k in ["整套", "套件", "kit", "全套"]):
                    ev_list = ["hover", "click", "confirm", "cancel", "panel_open", "panel_close", "error"]
                else:
                    if any(k in ql for k in ["悬停", "hover"]):
                        ev_list.append("hover")
                    if any(k in ql for k in ["确认", "confirm"]):
                        ev_list.append("confirm")
                    elif any(k in ql for k in ["点击", "按钮", "click", "button"]):
                        ev_list.append("click")
                    if any(k in ql for k in ["取消", "返回", "cancel"]):
                        ev_list.append("cancel")
                    if any(k in ql for k in ["打开界面", "打开背包", "打开菜单", "panel_open", "open"]):
                        ev_list.append("panel_open")
                    if any(k in ql for k in ["关闭界面", "关闭背包", "panel_close", "close"]):
                        ev_list.append("panel_close")
                    if any(k in ql for k in ["报错", "错误", "失败", "error"]):
                        ev_list.append("error")
                if not ev_list:
                    ev_list = ["click"]
                res = GameInteractionRenderer.render_ui_sound_kit(output_dir=output_dir, vault_dir=vault_dir, style=ui_style, events=ev_list)
                outputs.append({"request": q, "category": "ui", "result": res})
                for ev_name, ev_meta in res["events"].items():
                    manifest_entries.append({
                        "event_name": f"sfx_ui_{ev_name}",
                        "files": [os.path.basename(ev_meta["output_wav"])],
                        "round_robin": False,
                        "pitch_range": [0.98, 1.02],
                        "source_type": ev_meta["source_type"],
                        "lead_silence_ms": ev_meta["lead_silence_ms"],
                    })
                continue

            # 3. Footstep intent
            surf = None
            for kw, canonical in OpenRealFoleyFetcher.SURFACE_ALIASES.items():
                if canonical in ("snow", "gravel", "wood_floor", "puddle", "concrete", "carpet") and kw in ql:
                    surf = canonical
                    break
            if surf is not None or any(k in ql for k in ["走路", "脚步", "踩", "footstep", "walk"]):
                surf = surf or "wood_floor"
                if is_oneshot:
                    pack_dir = os.path.join(output_dir, f"footsteps_{surf}_oneshots")
                    res = GameInteractionRenderer.render_footstep_oneshot_pack(surface=surf, output_dir=pack_dir, vault_dir=vault_dir, n_variants=5)
                    outputs.append({"request": q, "category": "footstep_oneshot_pack", "result": res})
                    manifest_entries.append({
                        "event_name": f"sfx_footstep_{surf}",
                        "files": [os.path.relpath(v["output_wav"], output_dir) for v in res["variants"]],
                        "round_robin": True,
                        "pitch_range": [0.94, 1.06],
                        "source_type": res["source_type"],
                        "lead_silence_ms": max(v["lead_silence_ms"] for v in res["variants"]),
                    })
                else:
                    out_wav = os.path.join(output_dir, f"{idx:02d}_footsteps_{surf}.wav")
                    if surf in ("snow", "gravel", "wood_floor", "puddle"):
                        res = RealFoleyFootstepRenderer.render(surface=surf, output_wav=out_wav, vault_dir=vault_dir, n_steps=6)
                    else:
                        pack = GameInteractionRenderer.render_footstep_oneshot_pack(surface=surf, output_dir=os.path.join(output_dir, f"footsteps_{surf}_oneshots"), vault_dir=vault_dir, n_variants=4)
                        res = pack
                    outputs.append({"request": q, "category": "footstep", "result": res})
                    manifest_entries.append({
                        "event_name": f"sfx_footstep_{surf}_seq",
                        "files": [os.path.basename(out_wav)] if "output_wav" in res else [os.path.basename(v["output_wav"]) for v in res["variants"]],
                        "round_robin": "variants" in res,
                        "pitch_range": [0.95, 1.05],
                        "source_type": res["source_type"],
                    })
                continue

            # 4. Fallback: live Wikimedia Commons open audio search (Fail-Loud if nothing found)
            fetched = OpenRealFoleyFetcher.fetch_real_foley(q, vault_dir=vault_dir, limit=2)
            outputs.append({
                "request": q,
                "category": "open_wikimedia_search",
                "result": fetched,
                "warning": None if fetched["files"] else "未命中内置真录音槽位且检索为空，未偷偷回退假合成，请提供更具体的英文关键词或本地 WAV。",
            })

        manifest_path = os.path.join(output_dir, "sound_bank_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump({
                "engine": "SoundForge v4.0 Game-Ready Real-Foley Unified",
                "sample_rate": 48000,
                "channels": 2,
                "events": manifest_entries,
            }, mf, ensure_ascii=False, indent=2)

        return {
            "ok": True,
            "output_dir": output_dir,
            "manifest_path": manifest_path,
            "total_requests": len(requests),
            "manifest_events": len(manifest_entries),
            "outputs": outputs,
        }


class CinematicRecipeEngine:
    """
    维度 1：电影/3A 游戏“错位真实素材”智能配方引擎
    - 预置高口碑电影配方（dragon_breath / fire_breath / sword_parry），每个声层定义标准真实素材槽位关键词
      （例如：propane_torch/gas_ignition, crocodile_growl/lion_growl, jet_engine/waterfall, fire_crackle/bacon_fry）。
    - 自动扫描用户的 sample_vault_dir：命中真实录音立即替换；缺失槽位自动回退到无电子味的有机物理干声
      （或可选调用 default_ai_provider 生成干声并缓存），保证零代码改动即可“丢进真素材就质变”。
    """

    SLOT_KEYWORDS: Dict[str, List[str]] = {
        "fire_ignition": ["propane", "torch", "gas_ignition", "fire_ignition", "ignition", "flamethrower"],
        "beast_growl": ["crocodile", "lion", "bear", "camel", "dragon_growl", "beast_growl", "monster_growl", "growl"],
        "fire_jet_roar": ["jet_engine", "waterfall", "fire_roar", "fire_jet", "flame_roar", "jet_roar"],
        "fire_crackle": ["fire_crackle", "crackle", "bacon", "dry_leaves", "embers", "campfire"],
        "falling_pebbles": ["pebbles", "falling_rocks", "rock_debris", "gravel_fall", "debris_stone"],
        "sword_parry_ring": ["sword_parry", "sword_clash", "blade_clash", "steel_ring", "parry"],
        "blade_scrape": ["blade_scrape", "sword_scrape", "metal_scrape"],
    }

    @classmethod
    def resolve_slot_wav(
        cls,
        slot_name: str,
        vault_dir: Optional[str],
        cache_dir: str,
        sample_rate: int = 48000,
    ) -> Tuple[str, str]:
        """返回 (wav_path, source_tag: 'real_vault_sample' | 'organic_procedural_stem')"""
        if vault_dir and os.path.isdir(vault_dir):
            kws = cls.SLOT_KEYWORDS.get(slot_name, [slot_name])
            for root, _, files in os.walk(vault_dir):
                for fname in sorted(files):
                    if not fname.lower().endswith(".wav"):
                        continue
                    low = fname.lower()
                    if any(k in low for k in kws):
                        return os.path.join(root, fname), "real_vault_sample"

        # 缺失真实录音时，生成高阶有机流体/生物干声缓存（彻底告别单载波 FM 电子味）
        os.makedirs(cache_dir, exist_ok=True)
        out_path = os.path.join(cache_dir, f"organic_{slot_name}.wav")
        if not os.path.isfile(out_path):
            st = cls._synthesize_organic_slot(slot_name, sample_rate)
            SoundForgeEngine._write_wav_file(out_path, st, sample_rate, bit_depth=24)
        return out_path, "organic_procedural_stem"

    @staticmethod
    def _smooth_lfo(n: int, fc: float, sr: int, rng: np.random.Generator) -> np.ndarray:
        lfo = DSPPrimitives.biquad_filter(rng.standard_normal(n).astype(np.float32), fc, sr, "low", order=2)
        return (lfo / max(1e-6, float(np.std(lfo)))).astype(np.float32)

    @classmethod
    def _synthesize_organic_slot(cls, slot_name: str, sr: int) -> np.ndarray:
        rng = np.random.default_rng(int.from_bytes(hashlib.md5(slot_name.encode("utf-8")).digest()[:4], "little"))
        if slot_name == "falling_pebbles":
            return EnvironmentInteractionEngine.synthesize_falling_pebbles_stereo(sr, 2.4, 18, seed=90901)

        if slot_name == "fire_ignition":
            n = int(0.95 * sr)
            t = np.arange(n, dtype=np.float32) / sr
            atk = np.clip(t / 0.012, 0.0, 1.0) ** 0.6
            turb = np.clip(1.0 + 0.45 * cls._smooth_lfo(n, 18.0, sr, rng), 0.2, 2.0)
            pL, pR = DSPPrimitives.pink_noise(n, rng), DSPPrimitives.pink_noise(n, rng)
            bL, bR = DSPPrimitives.brown_noise(n, rng), DSPPrimitives.brown_noise(n, rng)
            L = np.tanh((
                DSPPrimitives.biquad_filter(bL, (32.0, 190.0), sr, "band") * atk * np.exp(-t / 0.24) * 1.4
                + DSPPrimitives.biquad_filter(pL, (180.0, 1800.0), sr, "band") * atk * np.exp(-t / 0.14) * turb
                + DSPPrimitives.biquad_filter(pL, (1800.0, 9500.0), sr, "band") * atk * np.exp(-t / 0.055) * 0.85
            ) * 1.6)
            R = np.tanh((
                DSPPrimitives.biquad_filter(bR, (32.0, 190.0), sr, "band") * atk * np.exp(-t / 0.24) * 1.4
                + DSPPrimitives.biquad_filter(pR, (180.0, 1800.0), sr, "band") * atk * np.exp(-t / 0.14) * turb
                + DSPPrimitives.biquad_filter(pR, (1800.0, 9500.0), sr, "band") * atk * np.exp(-t / 0.055) * 0.85
            ) * 1.6)
            st = np.stack([L, R], axis=-1).astype(np.float32)
            return st * (0.88 / max(1e-6, float(np.max(np.abs(st)))))

        if slot_name == "fire_jet_roar":
            n = int(2.35 * sr)
            env = np.ones(n, dtype=np.float32)
            r_n, f_s = int(0.06 * sr), int(1.50 * sr)
            env[:r_n] = np.linspace(0.0, 1.0, r_n, dtype=np.float32) ** 0.7
            env[f_s:] = np.exp(-np.linspace(0.0, 4.8, n - f_s, dtype=np.float32))
            l_lo = np.clip(0.85 + 0.40 * cls._smooth_lfo(n, 9.0, sr, rng), 0.25, 1.8)
            l_mL = np.clip(0.80 + 0.48 * cls._smooth_lfo(n, 22.0, sr, rng), 0.15, 1.9)
            l_mR = np.clip(0.80 + 0.48 * cls._smooth_lfo(n, 21.0, sr, rng), 0.15, 1.9)
            l_hi = np.clip(0.75 + 0.50 * cls._smooth_lfo(n, 38.0, sr, rng), 0.15, 1.8)
            bL, bR = DSPPrimitives.brown_noise(n, rng), DSPPrimitives.brown_noise(n, rng)
            pL, pR = DSPPrimitives.pink_noise(n, rng), DSPPrimitives.pink_noise(n, rng)
            L = (DSPPrimitives.biquad_filter(bL, (40.0, 240.0), sr, "band") * l_lo * 1.25
                 + DSPPrimitives.biquad_filter(pL, (260.0, 2100.0), sr, "band") * l_mL * 1.05
                 + DSPPrimitives.biquad_filter(pL, (2200.0, 8800.0), sr, "band") * l_hi * 0.52) * env
            R = (DSPPrimitives.biquad_filter(bR, (40.0, 240.0), sr, "band") * l_lo * 1.25
                 + DSPPrimitives.biquad_filter(pR, (260.0, 2100.0), sr, "band") * l_mR * 1.05
                 + DSPPrimitives.biquad_filter(pR, (2200.0, 8800.0), sr, "band") * l_hi * 0.52) * env
            st = np.stack([L, R], axis=-1).astype(np.float32)
            return st * (0.88 / max(1e-6, float(np.max(np.abs(st)))))

        if slot_name == "fire_crackle":
            n = int(2.60 * sr)
            L, R = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
            for _ in range(360):
                pos = int(rng.beta(1.3, 2.2) * (n - 300))
                gl = int(rng.uniform(0.0008, 0.0052) * sr)
                if pos + gl >= n or gl < 8:
                    continue
                pulse = rng.standard_normal(gl).astype(np.float32) * np.exp(-np.linspace(0, 6.5, gl, dtype=np.float32))
                amp = min(1.2, float((rng.pareto(2.2) + 0.3) * 0.25))
                pan = float(rng.uniform(0.15, 0.85))
                L[pos:pos + gl] += pulse * amp * (1.0 - pan)
                R[pos:pos + gl] += pulse * amp * pan
            L = DSPPrimitives.biquad_filter(L, (2200.0, 14500.0), sr, "band")
            R = DSPPrimitives.biquad_filter(R, (2200.0, 14500.0), sr, "band")
            st = np.stack([L, R], axis=-1).astype(np.float32)
            return st * (0.88 / max(1e-6, float(np.max(np.abs(st)))))

        # beast_growl (声门脉冲 + 喉部粗粝颤动 + 胸/喉/口三腔体共振峰)
        dur = 2.20
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / sr
        f0 = np.clip(np.interp(t, [0.0, 0.28, 0.55, 1.35, dur], [42.0, 56.0, 48.0, 35.0, 29.0]) * (1.0 + 0.09 * cls._smooth_lfo(n, 28.0, sr, rng)), 22.0, 90.0)
        saw = (np.cumsum(2.0 * math.pi * f0 / sr) / (2.0 * math.pi)) % 1.0
        glottal = (((saw ** 0.45) * np.exp(-3.2 * saw) - 0.18) * np.clip(0.75 + 0.55 * cls._smooth_lfo(n, 19.0, sr, rng), 0.15, 1.6)).astype(np.float32)
        g_env = np.clip(np.abs(glottal) * 2.2 + 0.25, 0.2, 1.8)
        bL, bR = DSPPrimitives.pink_noise(n, rng), DSPPrimitives.pink_noise(n, rng)
        chest = DSPPrimitives.biquad_filter(glottal, (50.0, 155.0), sr, "band") * 1.85
        thL = DSPPrimitives.biquad_filter(glottal + 0.35 * bL * g_env, (190.0, 420.0), sr, "band") * 1.15
        thR = DSPPrimitives.biquad_filter(glottal + 0.35 * bR * g_env, (190.0, 420.0), sr, "band") * 1.15
        snL = DSPPrimitives.biquad_filter(0.55 * glottal + 0.65 * bL * g_env, (550.0, 1450.0), sr, "band") * 0.65
        snR = DSPPrimitives.biquad_filter(0.55 * glottal + 0.65 * bR * g_env, (550.0, 1450.0), sr, "band") * 0.65
        env = np.ones(n, dtype=np.float32)
        env[:int(0.18 * sr)] = np.linspace(0.0, 1.0, int(0.18 * sr), dtype=np.float32) ** 1.4
        env[int(1.30 * sr):] = np.exp(-np.linspace(0.0, 4.2, n - int(1.30 * sr), dtype=np.float32))
        st = np.stack([np.tanh((chest + thL + snL) * env * 1.45), np.tanh((chest + thR + snR) * env * 1.45)], axis=-1).astype(np.float32)
        return st * (0.88 / max(1e-6, float(np.max(np.abs(st)))))


# ============================================================================
# 10. SoundForge 核心引擎 (Section 2.1 & Section 15 全接口实现)
# ============================================================================

class SoundForgeEngine:
    """
    SoundForge v2.0 核心引擎：统一管理视觉分析、动作多阶段微时序编排、物理声学合成、
    三维双耳 HRTF 空间声学、帧级同步时间轴、频谱防掩蔽动态混音、SoundQA 自动修复与多格式导出。
    """

    def __init__(self, workspace_dir: Optional[str] = None, sample_rate: int = 48000) -> None:
        self.sample_rate = sample_rate
        self.workspace_dir = workspace_dir or os.path.abspath("./soundforge_workspace")
        os.makedirs(self.workspace_dir, exist_ok=True)

        self.scene_analyzer = SceneAnalyzer()
        self.motion_analyzer = MotionAudioAnalyzer()
        self.material_engine = ObjectMaterialRecognition()
        self.phase_detector = ActionPhaseDetection()
        self.layer_composer = SoundLayerComposer()
        self.sound_director = SoundDirector()
        self.prompt_engine = SoundPromptEngine()
        self.reference_matcher = ReferenceSoundMatcher()

        self.weapon_engine = WeaponSoundEngine(self.material_engine)
        self.footstep_engine = FootstepEngine()
        self.cloth_engine = ClothSoundEngine()
        self.body_engine = BodyImpactEngine()
        self.impact_core = ImpactCore(self.material_engine)
        self.explosion_engine = ExplosionEngine()
        self.energy_engine = EnergySoundEngine()
        self.spatial_core = SpatialSoundCore()
        self.qa_engine = SoundQAAndRepair()

        # 项目状态存储
        self.current_scene: Optional[SceneDescription] = None
        self.action_events: Dict[str, ActionEvent] = {}
        self.sound_events: Dict[str, SoundEvent] = {}
        self.audio_assets: Dict[str, AudioAsset] = {}
        self.event_buffers: Dict[str, np.ndarray] = {}
        self.stems: Dict[str, np.ndarray] = {}
        self.master_mix: Optional[np.ndarray] = None
        self.fps: float = 24.0
        self.preset: str = CinematicPreset.HOLLYWOOD_ACTION.value
        self.enable_acoustic_propagation_delay: bool = False
        self.loudness_standard: str = LoudnessStandard.FILM.value
        self.total_duration_s: Optional[float] = None
        # v3.0 Unified Hybrid 配置
        self.sample_vault_dir: Optional[str] = None
        self.ir_vault_dir: Optional[str] = None
        self.custom_ir_wav: Optional[str] = None
        self.default_ai_provider: Optional[str] = None
        self.hard_vacuum_ms: float = 0.0
        self.master_stereo_width: float = 1.35
        self.enable_env_interactions: bool = True
        self.ai_adapter = AIAudioProviderAdapter(cache_dir=os.path.join(self.workspace_dir, "ai_stem_cache"))

    def reset_session(self) -> Dict[str, Any]:
        """清空本引擎累积的场景、事件、音频缓冲、分轨与母带（避免上一次调用的声音混入下一次）"""
        cleared = len(self.sound_events)
        self.current_scene = None
        self.action_events = {}
        self.sound_events = {}
        self.audio_assets = {}
        self.event_buffers = {}
        self.stems = {}
        self.master_mix = None
        self.total_duration_s = None
        return {"status": "reset", "cleared_sound_events": cleared}

    def _invalidate_mix(self) -> None:
        """新增或修改事件后，旧的分轨与母带已过期，下次混音/导出时重新渲染"""
        self.stems = {}
        self.master_mix = None

    def _spatialize_source(
        self,
        event_type: str,
        mono_signal: np.ndarray,
        intensity: float = 0.85,
        material: Optional[str] = None,
        variation_idx: int = 0,
        **spatial_kwargs: Any,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """声源整形（次声隔离 + 高频细节 + 类别电平）→ 三维空间化；整形参数写入 spatial_meta"""
        shaped, src_meta = SourceShaping.shape(
            mono_signal, event_type, self.sample_rate,
            intensity=intensity, material=material, variation_idx=variation_idx,
        )
        spatial_kwargs.setdefault("sample_rate", self.sample_rate)
        spatial_kwargs.setdefault("custom_ir_wav", self.custom_ir_wav)
        stereo, sp_meta = self.spatial_core.process_spatial_audio(
            mono_signal=shaped, distance_rolloff=src_meta["distance_rolloff"], **spatial_kwargs
        )
        sp_meta["source_shaping"] = src_meta
        return stereo, sp_meta

    # ------------------------------------------------------------------------
    # Section 15 标准核心接口实现
    # ------------------------------------------------------------------------


    # ------------------------------------------------------------------------
    # v3.0 混合声源接口：真实 WAV 素材叠层 + AI 干声接入 + 物理拟音自动回退
    # ------------------------------------------------------------------------


    def render_door_sfx(
        self,
        action: str = "open",
        output_wav: str = "door_sfx.wav",
        material: str = "wood",
        vault_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_vault = vault_dir or os.path.join(self.workspace_dir, "real_sample_vault")
        return GameInteractionRenderer.render_door(action=action, output_wav=output_wav, vault_dir=target_vault, material=material)

    def render_ui_sound_kit(
        self,
        output_dir: str,
        style: str = "minimal_glass_wood",
        events: Optional[List[str]] = None,
        vault_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_vault = vault_dir or os.path.join(self.workspace_dir, "real_sample_vault")
        return GameInteractionRenderer.render_ui_sound_kit(output_dir=output_dir, vault_dir=target_vault, style=style, events=events)

    def auto_game_sfx(
        self,
        requests: List[str],
        output_dir: str,
        ui_style: str = "minimal_glass_wood",
        vault_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_vault = vault_dir or os.path.join(self.workspace_dir, "real_sample_vault")
        return AutoGameSFXRouter.route_and_render(requests=requests, output_dir=output_dir, vault_dir=target_vault, ui_style=ui_style)

    def fetch_open_real_foley(
        self,
        slot_or_query: str,
        vault_dir: Optional[str] = None,
        limit: int = 4,
    ) -> Dict[str, Any]:
        target_vault = vault_dir or os.path.join(self.workspace_dir, "real_sample_vault")
        return OpenRealFoleyFetcher.fetch_real_foley(slot_or_query, vault_dir=target_vault, limit=limit)

    def render_real_footsteps(
        self,
        surface: str,
        output_wav: str,
        vault_dir: Optional[str] = None,
        n_steps: int = 6,
        ms_width: Optional[float] = None,
        target_peak_db: float = -1.5,
    ) -> Dict[str, Any]:
        target_vault = vault_dir or os.path.join(self.workspace_dir, "real_sample_vault")
        return RealFoleyFootstepRenderer.render(
            surface=surface,
            output_wav=output_wav,
            vault_dir=target_vault,
            n_steps=int(n_steps),
            ms_width=ms_width,
            target_peak_db=float(target_peak_db),
        )

    def bootstrap_vault_layout(self, base_dir: str) -> Dict[str, Any]:
        """一键创建标准真录音素材库 + 真实空间 IR 库目录骨架，并返回各目录推荐放置的素材清单"""
        sample_dirs = [
            "fire_ignition", "beast_growl", "fire_jet_roar", "fire_crackle",
            "falling_pebbles", "sword_parry_ring", "blade_scrape", "footsteps", "whoosh",
        ]
        ir_dir = os.path.join(base_dir, "real_ir_vault")
        samples_root = os.path.join(base_dir, "real_sample_vault")
        os.makedirs(ir_dir, exist_ok=True)
        for d in sample_dirs:
            os.makedirs(os.path.join(samples_root, d), exist_ok=True)
        return {
            "status": "created",
            "sample_vault_dir": os.path.abspath(samples_root),
            "ir_vault_dir": os.path.abspath(ir_dir),
            "slot_recommendations": {
                "fire_ignition": "真实喷火器 / 燃气灶点火爆燃 WAV (Propane Torch / Gas Ignition)",
                "beast_growl": "真实鳄鱼 / 狮子 / 熊 / 骆驼喉音 WAV (引擎会自动降调增重)",
                "fire_jet_roar": "真实喷气引擎近录 / 瀑布低频轰鸣 WAV",
                "fire_crackle": "真实木柴燃烧 / 煎培根 / 揉干树叶 WAV",
                "falling_pebbles": "真实碎石砸地 / 岩屑滚落 WAV",
                "real_ir_vault": "放入 OpenAIR 等真实录制的山洞/大教堂/峡谷 IR WAV（文件名含 cave / castle / valley 即可自动识别）",
            },
        }

    def render_cinematic_recipe(
        self,
        recipe_name: str = "dragon_breath",
        output_master_wav: Optional[str] = None,
        sample_vault_dir: Optional[str] = None,
        ir_vault_dir: Optional[str] = None,
        custom_ir_wav: Optional[str] = None,
        environment_type: Optional[str] = None,
        hard_vacuum_ms: float = 75.0,
        stereo_width: float = 1.50,
        loudness_standard: str = LoudnessStandard.YOUTUBE.value,
        enable_env_interactions: bool = True,
        export_stems: bool = False,
    ) -> Dict[str, Any]:
        """一键渲染内置 5 维电影级大招配方（自动优先匹配真录音槽位与真实 IR，缺失时无缝回退有机物理干声）"""
        vault = sample_vault_dir or self.sample_vault_dir
        ir_dir = ir_vault_dir or self.ir_vault_dir
        cache_dir = os.path.join(self.workspace_dir, "organic_slot_cache")
        env = environment_type or ("underground_cave" if recipe_name == "dragon_breath" else "open_battlefield")
        resolved_ir = custom_ir_wav or IRVaultManager.find_ir_for_environment(ir_dir, env)

        slot_sources: Dict[str, Dict[str, str]] = {}
        def _slot(name: str) -> str:
            p, tag = CinematicRecipeEngine.resolve_slot_wav(name, vault, cache_dir, self.sample_rate)
            slot_sources[name] = {"wav": os.path.basename(p), "source": tag}
            return p

        p_ign = _slot("fire_ignition")
        p_roar = _slot("fire_jet_roar")
        p_crackle = _slot("fire_crackle")

        actions: List[Dict[str, Any]] = [
            {
                "action_id": "rec_01_inhale_sweep",
                "action_type": "energy_charge",
                "contact_timestamp": 0.66,
                "velocity": 13.0,
                "track_name": TrackType.CINEMATIC_FX.value,
                "sync_anchor": "peak",
                "direction": "center",
                "spatial_position": {"x": 0.0, "y": 0.5, "z": 2.0},
                "attack_db": 0.0,
                "bus_saturation": 0.5,
                "multiband_amount": 0.30,
                "layers": [{
                    "wav_path": p_ign, "offset_ms": 0.0, "trim_start_s": 0.0, "trim_end_s": 0.58,
                    "reverse": True, "pitch_semitones": 2.5, "gain_db": -2.5,
                    "highpass_hz": 140.0, "sweep_start_hz": 480.0, "sweep_end_hz": 5600.0,
                    "fade_in_ms": 40.0, "fade_out_ms": 10.0,
                }],
            },
            {
                "action_id": "rec_02_ignition_blast",
                "action_type": "explosion",
                "contact_timestamp": 0.76,
                "velocity": 22.0,
                "track_name": TrackType.EXPLOSION.value,
                "sync_anchor": "transient",
                "direction": "center",
                "spatial_position": {"x": 0.0, "y": 0.4, "z": 1.8},
                "attack_db": 4.8,
                "bus_saturation": 1.65,
                "multiband_amount": 0.52,
                "layers": [
                    {"wav_path": p_ign, "offset_ms": 0.0, "pitch_semitones": -0.5, "gain_db": 1.8, "highpass_hz": 110.0, "saturation_drive": 1.6},
                    {"wav_path": p_ign, "offset_ms": 14.0, "pitch_semitones": -9.0 if recipe_name == "dragon_breath" else -7.0, "pitch_mode": "resample", "gain_db": 3.0, "lowpass_hz": 400.0, "saturation_drive": 1.2},
                    {"wav_path": p_crackle, "offset_ms": 16.0, "trim_start_s": 0.0, "trim_end_s": 0.80, "gain_db": -2.5, "highpass_hz": 2600.0},
                ],
            },
            {
                "action_id": "rec_04_flame_torrent",
                "action_type": "energy_beam",
                "contact_timestamp": 0.86,
                "velocity": 19.0,
                "track_name": TrackType.WEAPON.value,
                "sync_anchor": "transient",
                "direction": "left_to_right",
                "spatial_position": {"x": 0.0, "y": 0.3, "z": 2.1},
                "attack_db": 2.5,
                "bus_saturation": 1.30,
                "multiband_amount": 0.48,
                "layers": [
                    {"wav_path": p_roar, "offset_ms": 0.0, "pitch_semitones": -5.0 if recipe_name == "dragon_breath" else -3.0, "pitch_mode": "resample", "gain_db": 1.5, "sweep_start_hz": 6200.0, "sweep_end_hz": 850.0, "sweep_curve": "bell", "saturation_drive": 1.1},
                    {"wav_path": p_roar, "offset_ms": 95.0, "pitch_semitones": 2.0, "pitch_mode": "phase_vocoder", "time_stretch": 1.15, "gain_db": -3.0, "highpass_hz": 520.0, "sweep_start_hz": 7200.0, "sweep_end_hz": 1400.0, "pan": 0.28},
                ],
            },
            {
                "action_id": "rec_05_embers_tail",
                "action_type": "cloth_rustle",
                "contact_timestamp": 1.55,
                "velocity": 8.0,
                "track_name": TrackType.CLOTH.value,
                "sync_anchor": "none",
                "direction": "right_to_left",
                "spatial_position": {"x": 0.3, "y": -0.2, "z": 2.6},
                "attack_db": 1.8,
                "bus_saturation": 0.3,
                "multiband_amount": 0.25,
                "layers": [{"wav_path": p_crackle, "offset_ms": 0.0, "gain_db": -2.0, "highpass_hz": 2000.0, "variation_jitter": True, "fade_in_ms": 120.0, "fade_out_ms": 420.0}],
            },
        ]

        if recipe_name == "dragon_breath":
            p_growl = _slot("beast_growl")
            actions.insert(2, {
                "action_id": "rec_03_dragon_growl",
                "action_type": "body_impact",
                "contact_timestamp": 0.78,
                "velocity": 17.0,
                "track_name": TrackType.IMPACT.value,
                "sync_anchor": "none",
                "direction": "center",
                "spatial_position": {"x": 0.0, "y": 0.6, "z": 2.0},
                "attack_db": 2.2,
                "bus_saturation": 1.40,
                "multiband_amount": 0.45,
                "layers": [
                    {"wav_path": p_growl, "offset_ms": 0.0, "pitch_semitones": 0.0, "gain_db": 1.2, "highpass_hz": 38.0, "sweep_start_hz": 1600.0, "sweep_end_hz": 380.0, "saturation_drive": 1.2},
                    {"wav_path": p_growl, "offset_ms": 35.0, "pitch_semitones": -5.5, "pitch_mode": "resample", "gain_db": -0.5, "lowpass_hz": 280.0},
                ],
            })

        res = self.analyze_and_score_complete_scene(
            actions=actions,
            scene_hint={"environment_type": env, "ground_material": "stone_slab", "weather": "clear", "camera_distance_m": 2.2},
            preset=CinematicPreset.EPIC_FANTASY.value,
            fps=24.0,
            loudness_standard=loudness_standard,
            decompose_action_phases=False,
            output_master_wav=output_master_wav,
            export_stems=export_stems,
            sample_vault_dir=vault,
            ir_vault_dir=ir_dir,
            custom_ir_wav=resolved_ir,
            hard_vacuum_ms=hard_vacuum_ms,
            stereo_width=stereo_width,
            enable_env_interactions=enable_env_interactions,
        )
        res["recipe_name"] = recipe_name
        res["slot_sources"] = slot_sources
        res["resolved_ir_wav"] = resolved_ir
        return res

    def inspect_sample_vault(self, vault_dir: str) -> Dict[str, Any]:
        self.sample_vault_dir = os.path.abspath(vault_dir)
        return SampleVaultEngine.inspect_vault_directory(vault_dir, sample_rate=self.sample_rate)

    def generate_layered_samples(
        self,
        event_type: str,
        layers: List[Dict[str, Any]],
        sync_timestamp: float = 0.5,
        track_name: str = TrackType.CINEMATIC_FX.value,
        sync_anchor: str = "transient",
        intensity: float = 0.90,
        direction: str = "center",
        spatial_position: Optional[Dict[str, float]] = None,
        environment_type: Optional[str] = None,
        custom_ir_wav: Optional[str] = None,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        attack_db: float = 2.5,
        sustain_db: float = 0.0,
        bus_saturation: float = 0.55,
        multiband_amount: float = 0.35,
        action_id: str = "sample_layered_act",
        output_wav_path: Optional[str] = None,
        source_kind: str = "sample_layered",
    ) -> Dict[str, Any]:
        """加载真实 WAV 素材执行毫秒级叠层/变调/变速/倒放/电影后期，并直接进入 3D 空间与混音管线（不糊噪）"""
        pos = spatial_position or {"x": 0.0, "y": 0.0, "z": 2.0}
        env = environment_type or (self.current_scene.environment_type if self.current_scene else EnvironmentType.CASTLE.value)
        specs = [SampleLayerSpec(**{k: v for k, v in item.items() if k in SampleLayerSpec.__dataclass_fields__}) for item in layers]
        stereo_dry, layer_reports = SampleVaultEngine.render_layered_sfx(
            specs,
            sample_rate=self.sample_rate,
            attack_db=attack_db,
            sustain_db=sustain_db,
            bus_saturation=bus_saturation,
            multiband_amount=multiband_amount,
            variation_seed=len(self.sound_events) * 131 + 7,
        )
        stereo_wet, sp_meta = self.spatial_core.process_spatial_stereo(
            stereo_signal=stereo_dry * float(np.clip(intensity, 0.05, 1.2)),
            spatial_pos=pos,
            direction=direction,
            environment_type=env,
            occluded=occluded,
            occlusion_factor=occlusion_factor,
            sample_rate=self.sample_rate,
            custom_ir_wav=custom_ir_wav or self.custom_ir_wav,
        )
        sp_meta["source_shaping"] = {"source_kind": source_kind, "sync_anchor": sync_anchor}
        res = self._register_sound_event_and_asset(
            stereo_buf=stereo_wet,
            event_type=event_type,
            track_name=track_name,
            action_id=action_id,
            sync_timestamp=sync_timestamp,
            intensity=intensity,
            material=source_kind,
            velocity=10.0,
            direction=direction,
            spatial_pos=pos,
            sound_layers=layer_reports,
            spatial_meta=sp_meta,
            align_transient=(sync_anchor != "none"),
            output_wav_path=output_wav_path,
        )
        res["source_kind"] = source_kind
        return res

    def ingest_ai_stem(
        self,
        event_type: str,
        provider: str,
        sync_timestamp: float = 0.5,
        prompt: str = "",
        duration_s: float = 3.0,
        local_wav_path: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        track_name: str = TrackType.CINEMATIC_FX.value,
        sync_anchor: str = "transient",
        intensity: float = 0.90,
        pitch_semitones: float = 0.0,
        time_stretch: float = 1.0,
        gain_db: float = 0.0,
        attack_db: float = 1.5,
        bus_saturation: float = 0.30,
        spatial_position: Optional[Dict[str, float]] = None,
        direction: str = "center",
        environment_type: Optional[str] = None,
        custom_ir_wav: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
        action_id: str = "ai_stem_act",
        output_wav_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """接入外部 AI 音效模型干声（ElevenLabs / HTTP Webhook / 本地干声 WAV）并进入 3D 空间与混音管线"""
        wav_path, cache_hit = self.ai_adapter.fetch_or_generate_stem(
            provider=provider,
            prompt=prompt,
            duration_s=duration_s,
            local_wav_path=local_wav_path,
            endpoint_url=endpoint_url,
            extra_params=extra_params,
        )
        res = self.generate_layered_samples(
            event_type=event_type,
            layers=[{
                "wav_path": wav_path,
                "gain_db": gain_db,
                "pitch_semitones": pitch_semitones,
                "time_stretch": time_stretch,
                "saturation_drive": bus_saturation,
            }],
            sync_timestamp=sync_timestamp,
            track_name=track_name,
            sync_anchor=sync_anchor,
            intensity=intensity,
            direction=direction,
            spatial_position=spatial_position,
            environment_type=environment_type,
            custom_ir_wav=custom_ir_wav,
            attack_db=attack_db,
            bus_saturation=0.0,
            multiband_amount=0.25,
            action_id=action_id,
            output_wav_path=output_wav_path,
            source_kind="ai_stem",
        )
        res["ai_meta"] = {"provider": provider, "prompt": prompt, "cache_hit": cache_hit, "source_wav": wav_path}
        return res

    def detect_scene(
        self,
        video_path: Optional[str] = None,
        scene_hint: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self.current_scene = self.scene_analyzer.analyze_video_scene(video_path=video_path, scene_hint=scene_hint)
        return self.current_scene.to_dict()

    def detect_actions(
        self,
        video_path: Optional[str] = None,
        fps: float = 24.0,
        annotated_actions: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        self.fps = float(fps)
        detected = self.motion_analyzer.analyze_actions(
            video_path=video_path, fps=self.fps, annotated_actions=annotated_actions
        )
        for act in detected:
            self.action_events[act.action_id] = act
        return [a.to_dict() for a in detected]

    def detect_materials(self, primary_material: str, secondary_material: str = "steel") -> Dict[str, Any]:
        return self.material_engine.compute_collision_pair_profile(primary_material, secondary_material)

    def extract_motion_events(self, action_id: Optional[str] = None) -> List[Dict[str, Any]]:
        targets = [self.action_events[action_id]] if action_id and action_id in self.action_events else list(self.action_events.values())
        results: List[Dict[str, Any]] = []
        for act in targets:
            phases = self.phase_detector.decompose_action_phases(act, fps=self.fps)
            results.append({
                "action_id": act.action_id,
                "action_type": act.action_type,
                "contact_timestamp": act.contact_timestamp,
                "phases": phases,
            })
        return results

    def generate_weapon_sound(
        self,
        action_type: str = ActionType.SLASH.value,
        weapon_type: str = WeaponType.LONGSWORD.value,
        primary_material: str = MaterialType.STEEL.value,
        secondary_material: str = MaterialType.STEEL.value,
        velocity: float = 12.0,
        intensity: float = 0.90,
        sync_timestamp: float = 0.50,
        direction: str = "left_to_right",
        spatial_position: Optional[Dict[str, float]] = None,
        environment_type: Optional[str] = None,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        action_id: str = "manual_weapon_act",
        output_wav_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        pos = spatial_position or {"x": 0.0, "y": 0.0, "z": 2.2}
        env = environment_type or (self.current_scene.environment_type if self.current_scene else EnvironmentType.CASTLE.value)
        var_idx = len(self.sound_events)

        mono, layers = self.weapon_engine.synthesize_weapon_sound(
            action_type=action_type,
            weapon_type=weapon_type,
            primary_material=primary_material,
            secondary_material=secondary_material,
            velocity=velocity,
            intensity=intensity,
            sample_rate=self.sample_rate,
            variation_idx=var_idx,
        )
        if action_type in (ActionType.SWING.value, ActionType.SLASH.value, ActionType.HEAVY_CHOP.value):
            cloth_mono, _ = self.cloth_engine.synthesize_cloth_movement(
                material=MaterialType.LEATHER.value,
                has_armor_trim=True,
                velocity=velocity,
                duration=len(mono) / self.sample_rate,
                intensity=0.32 * intensity,
                sample_rate=self.sample_rate,
                variation_idx=var_idx,
            )
            m_len = min(len(mono), len(cloth_mono))
            mono[:m_len] += 0.25 * cloth_mono[:m_len]

        radial_v = velocity * 0.45 if action_type in (ActionType.THRUST.value, ActionType.ARROW_RELEASE.value) else 0.0
        stereo, sp_meta = self._spatialize_source(
            action_type, mono, intensity=intensity, material=primary_material, variation_idx=var_idx,
            spatial_pos=pos,
            direction=direction,
            radial_velocity_ms=radial_v,
            environment_type=env,
            occluded=occluded,
            occlusion_factor=occlusion_factor,
            sample_rate=self.sample_rate,
        )
        return self._register_sound_event_and_asset(
            stereo_buf=stereo,
            event_type=action_type,
            track_name=TrackType.WEAPON.value,
            action_id=action_id,
            sync_timestamp=sync_timestamp,
            intensity=intensity,
            material=f"{primary_material}_vs_{secondary_material}",
            velocity=velocity,
            direction=direction,
            spatial_pos=pos,
            sound_layers=layers,
            spatial_meta=sp_meta,
            output_wav_path=output_wav_path,
        )

    def generate_foley(
        self,
        foley_type: str = ActionType.WALK.value,
        ground_material: str = GroundMaterial.STONE_SLAB.value,
        cloth_material: str = MaterialType.CLOTH.value,
        has_armor_trim: bool = False,
        actor_mass_kg: float = 75.0,
        velocity: float = 2.5,
        intensity: float = 0.72,
        sync_timestamp: float = 0.50,
        spatial_position: Optional[Dict[str, float]] = None,
        environment_type: Optional[str] = None,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        action_id: str = "manual_foley_act",
        output_wav_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        pos = spatial_position or {"x": 0.0, "y": -0.8, "z": 2.5}
        env = environment_type or (self.current_scene.environment_type if self.current_scene else EnvironmentType.CASTLE.value)
        var_idx = len(self.sound_events)

        if foley_type in (ActionType.PUNCH.value, ActionType.KICK.value, ActionType.BODY_IMPACT.value, ActionType.OBJECT_FALL.value):
            mono, layers = self.body_engine.synthesize_body_impact(
                action_type=foley_type,
                actor_mass_kg=actor_mass_kg,
                velocity=velocity,
                intensity=intensity,
                wearing_armor=has_armor_trim,
                sample_rate=self.sample_rate,
                variation_idx=var_idx,
            )
            track = TrackType.IMPACT.value
            mat_label = f"body_{cloth_material}"
        elif foley_type in ("cloth", "cloth_rustle", ActionType.ROLL.value, ActionType.DODGE.value):
            mono, layers = self.cloth_engine.synthesize_cloth_movement(
                material=cloth_material,
                has_armor_trim=has_armor_trim,
                velocity=velocity,
                duration=0.32 if foley_type in (ActionType.ROLL.value, ActionType.DODGE.value) else 0.22,
                intensity=intensity,
                sample_rate=self.sample_rate,
                variation_idx=var_idx,
            )
            track = TrackType.CLOTH.value
            mat_label = cloth_material
        else:
            step_mono, layers = self.footstep_engine.synthesize_footstep(
                action_type=foley_type,
                ground_material=ground_material,
                actor_mass_kg=actor_mass_kg,
                velocity=velocity,
                intensity=intensity,
                sample_rate=self.sample_rate,
                step_index=var_idx,
            )
            cloth_mono, cloth_layers = self.cloth_engine.synthesize_cloth_movement(
                material=cloth_material,
                has_armor_trim=has_armor_trim,
                velocity=velocity,
                duration=len(step_mono) / self.sample_rate,
                intensity=0.35 * intensity,
                sample_rate=self.sample_rate,
                variation_idx=var_idx,
            )
            c_len = min(len(step_mono), len(cloth_mono))
            step_mono[:c_len] += 0.35 * cloth_mono[:c_len]
            mono = step_mono
            layers.extend(cloth_layers)
            track = TrackType.FOOTSTEP.value
            mat_label = ground_material

        stereo, sp_meta = self._spatialize_source(
            foley_type, mono, intensity=intensity, material=mat_label, variation_idx=var_idx,
            spatial_pos=pos,
            direction="center",
            environment_type=env,
            occluded=occluded,
            occlusion_factor=occlusion_factor,
            sample_rate=self.sample_rate,
        )
        return self._register_sound_event_and_asset(
            stereo_buf=stereo,
            event_type=foley_type,
            track_name=track,
            action_id=action_id,
            sync_timestamp=sync_timestamp,
            intensity=intensity,
            material=mat_label,
            velocity=velocity,
            direction="center",
            spatial_pos=pos,
            sound_layers=layers,
            spatial_meta=sp_meta,
            output_wav_path=output_wav_path,
        )

    def generate_impact(
        self,
        primary_material: str = MaterialType.STEEL.value,
        secondary_material: str = MaterialType.STONE.value,
        intensity: float = 0.92,
        preset: Optional[str] = None,
        sync_timestamp: float = 1.0,
        spatial_position: Optional[Dict[str, float]] = None,
        environment_type: Optional[str] = None,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        layer_weights: Optional[Dict[str, float]] = None,
        action_id: str = "manual_impact_act",
        output_wav_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        pos = spatial_position or {"x": 0.0, "y": 0.0, "z": 2.0}
        env = environment_type or (self.current_scene.environment_type if self.current_scene else EnvironmentType.CASTLE.value)
        active_preset = preset or self.preset
        var_idx = len(self.sound_events)

        mono, layers = self.impact_core.synthesize_six_layer_impact(
            primary_material=primary_material,
            secondary_material=secondary_material,
            intensity=intensity,
            preset=active_preset,
            sample_rate=self.sample_rate,
            variation_idx=var_idx,
            layer_weights=layer_weights,
        )
        stereo, sp_meta = self._spatialize_source(
            "cinematic_impact", mono, intensity=intensity, material=primary_material, variation_idx=var_idx,
            spatial_pos=pos,
            direction="center",
            environment_type=env,
            occluded=occluded,
            occlusion_factor=occlusion_factor,
            sample_rate=self.sample_rate,
        )
        return self._register_sound_event_and_asset(
            stereo_buf=stereo,
            event_type="cinematic_impact",
            track_name=TrackType.IMPACT.value,
            action_id=action_id,
            sync_timestamp=sync_timestamp,
            intensity=intensity,
            material=f"{primary_material}_on_{secondary_material}",
            velocity=15.0 * intensity,
            direction="radial",
            spatial_pos=pos,
            sound_layers=layers,
            spatial_meta=sp_meta,
            output_wav_path=output_wav_path,
        )

    def generate_explosion(
        self,
        scale: str = "large",
        explosion_type: str = "chemical",
        intensity: float = 0.96,
        sync_timestamp: float = 1.5,
        spatial_position: Optional[Dict[str, float]] = None,
        environment_type: Optional[str] = None,
        occluded: bool = False,
        occlusion_factor: float = 0.0,
        action_id: str = "manual_explosion_act",
        output_wav_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        pos = spatial_position or {"x": 0.5, "y": 0.0, "z": 6.0}
        env = environment_type or (self.current_scene.environment_type if self.current_scene else EnvironmentType.OPEN_BATTLEFIELD.value)
        var_idx = len(self.sound_events)

        mono, layers = self.explosion_engine.synthesize_explosion(
            scale=scale,
            explosion_type=explosion_type,
            intensity=intensity,
            sample_rate=self.sample_rate,
            variation_idx=var_idx,
        )
        stereo, sp_meta = self._spatialize_source(
            f"explosion_{scale}_{explosion_type}", mono, intensity=intensity, variation_idx=var_idx,
            spatial_pos=pos,
            direction="radial_expansion",
            environment_type=env,
            occluded=occluded,
            occlusion_factor=occlusion_factor,
            sample_rate=self.sample_rate,
        )
        return self._register_sound_event_and_asset(
            stereo_buf=stereo,
            event_type=f"explosion_{scale}_{explosion_type}",
            track_name=TrackType.EXPLOSION.value,
            action_id=action_id,
            sync_timestamp=sync_timestamp,
            intensity=intensity,
            material=explosion_type,
            velocity=340.0,
            direction="omnidirectional",
            spatial_pos=pos,
            sound_layers=layers,
            spatial_meta=sp_meta,
            output_wav_path=output_wav_path,
        )

    def generate_environment(
        self,
        environment_type: str = EnvironmentType.CASTLE.value,
        weather: str = "windy",
        duration: float = 3.0,
        intensity: float = 0.30,
        output_wav_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(2026)
        num_samples = max(1024, int(duration * self.sample_rate))
        t = np.arange(num_samples, dtype=np.float32) / self.sample_rate

        noise_L = DSPPrimitives.pink_noise(num_samples, rng=rng)
        noise_R = DSPPrimitives.pink_noise(num_samples, rng=rng)
        cutoff = 420.0 if environment_type in (EnvironmentType.CASTLE.value, EnvironmentType.UNDERGROUND_CAVE.value) else 950.0
        amb_L = DSPPrimitives.biquad_filter(noise_L, cutoff, self.sample_rate, btype="low")
        amb_R = DSPPrimitives.biquad_filter(noise_R, cutoff, self.sample_rate, btype="low")

        wind_mod = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.28 * t)
        stereo = np.stack([amb_L * wind_mod, amb_R * wind_mod], axis=-1) * (0.18 * intensity)
        return self._register_sound_event_and_asset(
            stereo_buf=stereo.astype(np.float32),
            event_type=f"ambience_{environment_type}_{weather}",
            track_name=TrackType.AMBIENCE.value,
            action_id="scene_ambience",
            sync_timestamp=0.0,
            intensity=intensity,
            material=environment_type,
            velocity=1.0,
            direction="stereo_wide",
            spatial_pos={"x": 0.0, "y": 0.0, "z": 1.0},
            sound_layers=[{"layer": "Pink-Noise Room Tone & Atmospheric Wind", "weather": weather}],
            spatial_meta={"environment_type": environment_type},
            align_transient=False,
            output_wav_path=output_wav_path,
        )

    def synchronize_audio(self, total_duration_s: Optional[float] = None) -> Dict[str, Any]:
        """6.1 ~ 6.4 将所有生成的音效事件按帧级精度、瞬态峰值补偿与可选物理声速延迟渲染到 11 条独立音轨"""
        max_end_s = max([ev.end_time for ev in self.sound_events.values()], default=2.0)
        if total_duration_s is not None:
            self.total_duration_s = float(total_duration_s)
        if self.total_duration_s is not None:
            max_end_s = max(max_end_s, self.total_duration_s)
        total_samples = max(1024, int(math.ceil((max_end_s + 0.6) * self.sample_rate)))

        self.stems = {t.value: np.zeros((total_samples, 2), dtype=np.float32) for t in TrackType}
        sync_report: List[Dict[str, Any]] = []

        for ev_id, ev in self.sound_events.items():
            buf = self.event_buffers.get(ev_id)
            if buf is None or len(buf) == 0:
                continue
            align_peak = ev.track_name not in (TrackType.AMBIENCE.value, TrackType.ENVIRONMENT.value, TrackType.MUSIC.value)
            anchor = ev.metadata.get("sync_anchor") or SOURCE_CATEGORY_PROFILES[get_source_category(ev.event_type)]["anchor"]
            phys_delay = (
                float(ev.metadata.get("spatial_dsp", {}).get("physical_propagation_delay_ms", 0.0))
                if self.enable_acoustic_propagation_delay
                else 0.0
            )
            start_sample, peak_comp_ms = FrameAccurateSync.compute_sample_accurate_start(
                ev.sync_timestamp, buf, self.sample_rate, align_transient_peak=align_peak,
                physical_delay_ms=phys_delay, anchor=anchor,
            )
            # 时间点太靠前时开头被截到 0：对齐点实际落点 vs 目标的偏差（QA 用来检测不同步）
            anchor_actual_s = start_sample / self.sample_rate + peak_comp_ms * 0.001
            ev.metadata["sync_error_ms"] = round((anchor_actual_s - ev.sync_timestamp) * 1000.0 - phys_delay, 2)
            end_sample = min(total_samples, start_sample + len(buf))
            copy_len = max(0, end_sample - start_sample)
            if copy_len > 0:
                track_key = ev.track_name if ev.track_name in self.stems else TrackType.IMPACT.value
                self.stems[track_key][start_sample:end_sample] += buf[:copy_len]
                ev.start_time = round(start_sample / self.sample_rate, 4)
                ev.end_time = round(end_sample / self.sample_rate, 4)
                ev.generation_status = "synced"
                sync_report.append({
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "track": track_key,
                    "target_sync_timestamp_s": ev.sync_timestamp,
                    "placed_start_s": ev.start_time,
                    "sync_anchor": anchor if align_peak else "none",
                    "transient_compensation_ms": peak_comp_ms,
                    "sync_error_ms": ev.metadata["sync_error_ms"],
                    "physical_propagation_delay_ms": phys_delay,
                    "sync_frame": int(round(ev.sync_timestamp * self.fps)),
                })

        return {
            "fps": self.fps,
            "sample_rate": self.sample_rate,
            "total_duration_s": round(total_samples / self.sample_rate, 3),
            "synced_events_count": len(sync_report),
            "sync_report": sync_report,
        }

    def mix_audio_tracks(
        self,
        loudness_standard: Optional[str] = None,
        total_duration_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        # 未显式指定时沿用本次会话的响度标准（修复：QA 修复后重混会被重置为 Film 的问题）
        if loudness_standard:
            self.loudness_standard = loudness_standard
        loudness_standard = self.loudness_standard
        if not self.stems:
            self.synchronize_audio(total_duration_s=total_duration_s)
        total_samples = max((len(b) for b in self.stems.values()), default=1024)
        vacuum_windows = self.sound_director.compute_dramatic_tension_and_vacuum_windows(list(self.sound_events.values()))
        hard_vac_windows: List[Dict[str, float]] = []
        if self.hard_vacuum_ms > 5.0:
            vac_s = self.hard_vacuum_ms * 0.001
            for ev in self.sound_events.values():
                if ev.track_name == TrackType.EXPLOSION.value and ev.intensity >= 0.85:
                    ve = max(0.0, ev.sync_timestamp - 0.006)
                    vs = max(0.0, ve - vac_s)
                    if ve - vs > 0.015:
                        hard_vac_windows.append({
                            "trigger_event_id": ev.event_id,
                            "vacuum_start_s": round(vs, 4),
                            "vacuum_end_s": round(ve, 4),
                            "attenuation_db": -38.0,
                        })
        self.master_mix, metrics = DynamicMixingAndLoudness.mix_stems_with_ducking(
            self.stems,
            total_samples=total_samples,
            sample_rate=self.sample_rate,
            loudness_standard=loudness_standard,
            vacuum_windows=vacuum_windows,
            hard_vacuum_windows=hard_vac_windows,
            stereo_width=self.master_stereo_width,
            sub_mono_hz=120.0,
        )
        return {
            "status": "mixed",
            "active_tracks": [k for k, v in self.stems.items() if float(np.max(np.abs(v))) > 1e-5],
            "director_vacuum_windows": vacuum_windows,
            "loudness_metrics": metrics,
        }

    def validate_audio(self) -> Dict[str, Any]:
        if self.master_mix is None:
            self.mix_audio_tracks()
        return self.qa_engine.validate_project_audio(
            list(self.sound_events.values()),
            self.event_buffers,
            self.master_mix if self.master_mix is not None else np.zeros((1024, 2), dtype=np.float32),
            self.sample_rate,
            loudness_standard=self.loudness_standard,
            fps=self.fps,
        )

    def repair_audio(self) -> Dict[str, Any]:
        qa_res = self.validate_audio()
        repairs = self.qa_engine.auto_repair_issues(
            qa_res["issues"], list(self.sound_events.values()), self.event_buffers, self.sample_rate
        )
        if repairs:
            self.synchronize_audio()
            self.mix_audio_tracks()
        post_qa = self.validate_audio()
        return {
            "repairs_executed": len(repairs),
            "repair_details": repairs,
            "post_repair_qa": post_qa,
        }

    def export_audio(
        self,
        output_path: str,
        export_stems: bool = False,
        bit_depth: int = 24,
        loudness_standard: Optional[str] = None,
    ) -> Dict[str, Any]:
        if loudness_standard and loudness_standard != self.loudness_standard:
            self.master_mix = None
        if self.master_mix is None:
            self.mix_audio_tracks(loudness_standard=loudness_standard)
        assert self.master_mix is not None

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        self._write_wav_file(output_path, self.master_mix, self.sample_rate, bit_depth=bit_depth)

        exported_stems: Dict[str, str] = {}
        if export_stems:
            base_dir = os.path.dirname(os.path.abspath(output_path))
            stem_prefix = os.path.splitext(os.path.basename(output_path))[0]
            for track_name, buf in self.stems.items():
                if float(np.max(np.abs(buf))) > 1e-5:
                    safe_name = track_name.lower().replace(" ", "_")
                    s_path = os.path.join(base_dir, f"{stem_prefix}_{safe_name}.wav")
                    self._write_wav_file(s_path, buf, self.sample_rate, bit_depth=bit_depth)
                    exported_stems[track_name] = s_path

        metrics = DynamicMixingAndLoudness.measure_loudness_and_peaks(self.master_mix, self.sample_rate)
        return {
            "master_wav_path": os.path.abspath(output_path),
            "sample_rate": self.sample_rate,
            "bit_depth": bit_depth,
            "channels": 2,
            "duration_s": round(len(self.master_mix) / self.sample_rate, 3),
            "loudness_metrics": metrics,
            "exported_stems": exported_stems,
        }

    def analyze_and_score_complete_scene(
        self,
        actions: List[Dict[str, Any]],
        scene_hint: Optional[Dict[str, Any]] = None,
        preset: str = CinematicPreset.HOLLYWOOD_ACTION.value,
        fps: float = 24.0,
        loudness_standard: str = LoudnessStandard.FILM.value,
        decompose_action_phases: bool = True,
        enable_propagation_delay: bool = False,
        output_master_wav: Optional[str] = None,
        export_stems: bool = False,
        sample_vault_dir: Optional[str] = None,
        custom_ir_wav: Optional[str] = None,
        default_ai_provider: Optional[str] = None,
        hard_vacuum_ms: float = 0.0,
        stereo_width: float = 1.35,
        ir_vault_dir: Optional[str] = None,
        enable_env_interactions: bool = False,
    ) -> Dict[str, Any]:
        """端到端一键完成场景理解 → 8阶段微时序编排 → 物理合成 → 双耳HRTF与空间混响 → 帧级同步 → 频谱闪避混音 → QA 修复与导出"""
        # 每次完整场景配乐都是独立作品：先清空上一次调用残留的事件与分轨
        self.reset_session()
        self.preset = preset
        self.loudness_standard = loudness_standard
        self.enable_acoustic_propagation_delay = enable_propagation_delay
        if sample_vault_dir is not None:
            self.sample_vault_dir = sample_vault_dir
        if custom_ir_wav is not None:
            self.custom_ir_wav = custom_ir_wav
        if default_ai_provider is not None:
            self.default_ai_provider = default_ai_provider
        if ir_vault_dir is not None:
            self.ir_vault_dir = ir_vault_dir
        self.hard_vacuum_ms = float(max(0.0, hard_vacuum_ms))
        self.master_stereo_width = float(np.clip(stereo_width, 0.5, 2.2))
        self.enable_env_interactions = bool(enable_env_interactions)

        scene_info = self.detect_scene(scene_hint=scene_hint)
        if not self.custom_ir_wav and self.ir_vault_dir:
            auto_ir = IRVaultManager.find_ir_for_environment(self.ir_vault_dir, scene_info["environment_type"])
            if auto_ir:
                self.custom_ir_wav = auto_ir
        detected_acts = self.detect_actions(fps=fps, annotated_actions=actions)
        # 保留原始 action 上附带的混合字段（layers / ai_stem / track_name / sync_anchor）
        raw_by_idx = {i: a for i, a in enumerate(actions)}
        for i, act_dict in enumerate(detected_acts):
            raw = raw_by_idx.get(i, {})
            for extra_k in ("layers", "ai_stem", "track_name", "sync_anchor", "attack_db", "bus_saturation", "multiband_amount", "direction"):
                if extra_k in raw and raw[extra_k] is not None:
                    act_dict[extra_k] = raw[extra_k]

        expanded_acts: List[Dict[str, Any]] = []
        for act_dict in detected_acts:
            # 显式提供真实采样叠层或 AI 干声时，不强制拆分为多余的物理子层
            use_decomp = decompose_action_phases and not act_dict.get("layers") and not act_dict.get("ai_stem")
            expanded_acts.extend(
                self.layer_composer.compose_micro_events_for_action(act_dict, decompose_complex=use_decomp)
            )

        generated_events: List[Dict[str, Any]] = []
        routing_counts: Dict[str, int] = {
            "sample_layered": 0,
            "vault_auto_sample": 0,
            "ai_stem": 0,
            "procedural_fallback": 0,
        }
        fallback_notes: List[Dict[str, str]] = []

        for act_dict in expanded_acts:
            act_type = act_dict["action_type"]
            ts = float(act_dict["contact_timestamp"])
            pos = act_dict.get("spatial_position", {"x": 0.0, "y": 0.0, "z": 2.5})
            vel = float(act_dict.get("velocity", 8.0))
            occ = bool(act_dict.get("occluded", False))
            occ_f = float(act_dict.get("occlusion_factor", 0.0))

            # ---- Tier 1A: 显式真实 WAV 叠层配方 ----
            if act_dict.get("layers"):
                res = self.generate_layered_samples(
                    event_type=act_type,
                    layers=act_dict["layers"],
                    sync_timestamp=ts,
                    track_name=act_dict.get("track_name", TrackType.CINEMATIC_FX.value),
                    sync_anchor=act_dict.get("sync_anchor", "transient"),
                    intensity=min(1.0, 0.65 + vel / 25.0),
                    direction=act_dict.get("direction", "center"),
                    spatial_position=pos,
                    environment_type=scene_info["environment_type"],
                    custom_ir_wav=self.custom_ir_wav,
                    occluded=occ,
                    occlusion_factor=occ_f,
                    attack_db=float(act_dict.get("attack_db", 2.5)),
                    bus_saturation=float(act_dict.get("bus_saturation", 0.55)),
                    multiband_amount=float(act_dict.get("multiband_amount", 0.35)),
                    action_id=act_dict["action_id"],
                    source_kind="sample_layered",
                )
                generated_events.append(res)
                routing_counts["sample_layered"] += 1
                continue

            # ---- Tier 1B: 显式 AI 音效干声（失败时自动回退） ----
            if act_dict.get("ai_stem"):
                ai_cfg = act_dict["ai_stem"]
                try:
                    res = self.ingest_ai_stem(
                        event_type=act_type,
                        provider=ai_cfg.get("provider", self.default_ai_provider or "local_wav"),
                        sync_timestamp=ts,
                        prompt=ai_cfg.get("prompt", f"Cinematic SFX: {act_type}"),
                        duration_s=float(ai_cfg.get("duration_s", 2.5)),
                        local_wav_path=ai_cfg.get("local_wav_path"),
                        endpoint_url=ai_cfg.get("endpoint_url"),
                        track_name=act_dict.get("track_name", TrackType.CINEMATIC_FX.value),
                        sync_anchor=act_dict.get("sync_anchor", "transient"),
                        intensity=float(ai_cfg.get("intensity", 0.90)),
                        pitch_semitones=float(ai_cfg.get("pitch_semitones", 0.0)),
                        time_stretch=float(ai_cfg.get("time_stretch", 1.0)),
                        gain_db=float(ai_cfg.get("gain_db", 0.0)),
                        spatial_position=pos,
                        direction=act_dict.get("direction", "center"),
                        environment_type=scene_info["environment_type"],
                        custom_ir_wav=self.custom_ir_wav,
                        action_id=act_dict["action_id"],
                    )
                    generated_events.append(res)
                    routing_counts["ai_stem"] += 1
                    continue
                except Exception as ai_exc:
                    fallback_notes.append({"action_id": act_dict["action_id"], "reason": f"AI stem 不可用 ({ai_exc})，已自动回退物理拟音"})

            # ---- Tier 2: 本地素材库目录按动作类型自动匹配真实 WAV ----
            vault_matches = SampleVaultEngine.find_matching_samples(self.sample_vault_dir, act_type)
            if vault_matches:
                picked = vault_matches[len(generated_events) % len(vault_matches)]
                res = self.generate_layered_samples(
                    event_type=act_type,
                    layers=[{"wav_path": picked, "variation_jitter": True}],
                    sync_timestamp=ts,
                    track_name=act_dict.get("track_name", TrackType.CINEMATIC_FX.value),
                    sync_anchor=act_dict.get("sync_anchor", "transient"),
                    intensity=min(1.0, 0.65 + vel / 25.0),
                    direction=act_dict.get("direction", "center"),
                    spatial_position=pos,
                    environment_type=scene_info["environment_type"],
                    custom_ir_wav=self.custom_ir_wav,
                    occluded=occ,
                    occlusion_factor=occ_f,
                    action_id=act_dict["action_id"],
                    source_kind="vault_auto_sample",
                )
                generated_events.append(res)
                routing_counts["vault_auto_sample"] += 1
                continue

            # ---- Tier 3: 无匹配素材/AI干声 -> 自动回退至原版物理拟音引擎 ----
            routing_counts["procedural_fallback"] += 1

            if act_type in (
                ActionType.DRAW_WEAPON.value,
                ActionType.SHEATHE_WEAPON.value,
                ActionType.SWING.value,
                ActionType.SLASH.value,
                ActionType.HEAVY_CHOP.value,
                ActionType.THRUST.value,
                ActionType.PARRY.value,
                ActionType.WEAPON_CLASH.value,
                ActionType.WEAPON_SPIN.value,
                ActionType.WEAPON_DROP.value,
                ActionType.BOW_DRAW.value,
                ActionType.ARROW_RELEASE.value,
                ActionType.THROW_OBJECT.value,
            ):
                res = self.generate_weapon_sound(
                    action_type=act_type,
                    weapon_type=act_dict.get("weapon_type") or WeaponType.LONGSWORD.value,
                    primary_material=act_dict.get("primary_material", MaterialType.STEEL.value),
                    secondary_material=act_dict.get("secondary_material", MaterialType.STEEL.value),
                    velocity=vel,
                    intensity=min(1.0, 0.55 + vel / 22.0),
                    sync_timestamp=ts,
                    direction="left_to_right" if vel > 6.0 else "center",
                    spatial_position=pos,
                    environment_type=scene_info["environment_type"],
                    occluded=occ,
                    occlusion_factor=occ_f,
                    action_id=act_dict["action_id"],
                )
                generated_events.append(res)
                if act_type in (ActionType.HEAVY_CHOP.value, ActionType.WEAPON_CLASH.value) and vel >= 10.0 and not act_dict.get("is_sub_layer"):
                    imp_res = self.generate_impact(
                        primary_material=act_dict.get("primary_material", MaterialType.STEEL.value),
                        secondary_material=act_dict.get("secondary_material", MaterialType.STONE.value),
                        intensity=min(1.0, 0.65 + vel / 25.0),
                        preset=preset,
                        sync_timestamp=ts,
                        spatial_position=pos,
                        environment_type=scene_info["environment_type"],
                        occluded=occ,
                        occlusion_factor=occ_f,
                        action_id=act_dict["action_id"],
                    )
                    generated_events.append(imp_res)

            elif act_type in (
                ActionType.WALK.value,
                ActionType.RUN.value,
                ActionType.SPRINT.value,
                ActionType.JUMP.value,
                ActionType.LAND.value,
                ActionType.ROLL.value,
                ActionType.DODGE.value,
                ActionType.PUNCH.value,
                ActionType.KICK.value,
                ActionType.BODY_IMPACT.value,
                ActionType.OBJECT_FALL.value,
                "cloth_rustle",
            ):
                res = self.generate_foley(
                    foley_type=act_type,
                    ground_material=act_dict.get("ground_material", scene_info["ground_material"]),
                    actor_mass_kg=float(act_dict.get("actor_mass_kg", 75.0)),
                    velocity=vel,
                    intensity=0.88 if act_type in (ActionType.LAND.value, ActionType.PUNCH.value, ActionType.KICK.value) else 0.65,
                    sync_timestamp=ts,
                    spatial_position=pos,
                    environment_type=scene_info["environment_type"],
                    occluded=occ,
                    occlusion_factor=occ_f,
                    action_id=act_dict["action_id"],
                )
                generated_events.append(res)

            elif act_type in (ActionType.EXPLOSION.value, ActionType.SHOCKWAVE.value):
                res = self.generate_explosion(
                    scale="large" if vel >= 12.0 else "medium",
                    explosion_type="shockwave" if act_type == ActionType.SHOCKWAVE.value else "chemical",
                    intensity=0.95,
                    sync_timestamp=ts,
                    spatial_position=pos,
                    environment_type=scene_info["environment_type"],
                    occluded=occ,
                    occlusion_factor=occ_f,
                    action_id=act_dict["action_id"],
                )
                generated_events.append(res)

            elif act_type in (
                ActionType.ENERGY_CHARGE.value,
                ActionType.ENERGY_RELEASE.value,
                ActionType.ENERGY_BEAM.value,
                ActionType.SPATIAL_SLASH.value,
            ):
                mono, layers = self.energy_engine.synthesize_energy_fx(
                    fx_type=act_type, duration=0.85, intensity=0.88, sample_rate=self.sample_rate, variation_idx=len(self.sound_events)
                )
                stereo, sp_meta = self._spatialize_source(
                    act_type, mono, intensity=0.88, variation_idx=len(self.sound_events),
                    spatial_pos=pos, direction="center", environment_type=scene_info["environment_type"],
                )
                res = self._register_sound_event_and_asset(
                    stereo_buf=stereo,
                    event_type=act_type,
                    track_name=TrackType.MAGIC.value,
                    action_id=act_dict["action_id"],
                    sync_timestamp=ts,
                    intensity=0.88,
                    material=MaterialType.MAGIC_ENERGY.value,
                    velocity=vel,
                    direction="center",
                    spatial_pos=pos,
                    sound_layers=layers,
                    spatial_meta=sp_meta,
                )
                generated_events.append(res)

            else:
                res = self.generate_impact(
                    primary_material=act_dict.get("primary_material", MaterialType.STEEL.value),
                    secondary_material=act_dict.get("secondary_material", MaterialType.STONE.value),
                    intensity=0.85,
                    preset=preset,
                    sync_timestamp=ts,
                    spatial_position=pos,
                    environment_type=scene_info["environment_type"],
                    occluded=occ,
                    occlusion_factor=occ_f,
                    action_id=act_dict["action_id"],
                )
                generated_events.append(res)

        # 维度 3：若开启环境物理互动微声，在强爆炸/重击后自动触发 -16dB 洞顶落石或森林树叶震颤
        env_interactions_added: List[str] = []
        if self.enable_env_interactions:
            env_t = scene_info["environment_type"]
            blast_events = [e for e in self.sound_events.values() if e.track_name == TrackType.EXPLOSION.value and e.intensity >= 0.85]
            for b_ev in blast_events[:2]:
                trig_t = round(b_ev.sync_timestamp + 0.38, 3)
                if env_t in (EnvironmentType.UNDERGROUND_CAVE.value, EnvironmentType.CASTLE.value, EnvironmentType.TUNNEL.value):
                    p_peb, _ = CinematicRecipeEngine.resolve_slot_wav(
                        "falling_pebbles", self.sample_vault_dir, os.path.join(self.workspace_dir, "organic_slot_cache"), self.sample_rate
                    )
                    self.generate_layered_samples(
                        event_type="env_falling_pebbles",
                        layers=[{"wav_path": p_peb, "gain_db": -10.0, "highpass_hz": 280.0, "fade_in_ms": 30.0, "fade_out_ms": 240.0}],
                        sync_timestamp=trig_t,
                        track_name=TrackType.FOOTSTEP.value,
                        sync_anchor="none",
                        intensity=0.72,
                        direction="right_to_left",
                        spatial_position={"x": -0.5, "y": 0.8, "z": 2.6},
                        environment_type=env_t,
                        attack_db=2.5,
                        bus_saturation=0.2,
                        multiband_amount=0.2,
                        action_id=f"{b_ev.action_id}_env_pebbles",
                        source_kind="env_interaction",
                    )
                    env_interactions_added.append(f"falling_pebbles@{trig_t}s")
                elif env_t == EnvironmentType.FOREST.value:
                    fol_st = EnvironmentInteractionEngine.synthesize_foliage_shake_stereo(self.sample_rate, 1.8)
                    fol_path = os.path.join(self.workspace_dir, "organic_slot_cache", "organic_foliage_shake.wav")
                    os.makedirs(os.path.dirname(fol_path), exist_ok=True)
                    self._write_wav_file(fol_path, fol_st, self.sample_rate, 24)
                    self.generate_layered_samples(
                        event_type="env_foliage_shake",
                        layers=[{"wav_path": fol_path, "gain_db": -12.0}],
                        sync_timestamp=trig_t,
                        track_name=TrackType.ENVIRONMENT.value,
                        sync_anchor="none",
                        intensity=0.65,
                        environment_type=env_t,
                        action_id=f"{b_ev.action_id}_env_foliage",
                        source_kind="env_interaction",
                    )
                    env_interactions_added.append(f"foliage_shake@{trig_t}s")

        max_ts = max([float(a.get("contact_timestamp", 1.0)) for a in expanded_acts], default=2.0) + 1.5
        self.generate_environment(
            environment_type=scene_info["environment_type"],
            weather=scene_info["weather"],
            duration=max_ts,
            intensity=0.25,
        )

        sync_info = self.synchronize_audio(total_duration_s=max_ts)
        mix_info = self.mix_audio_tracks(loudness_standard=loudness_standard, total_duration_s=max_ts)
        repair_info = self.repair_audio()

        export_info = None
        if output_master_wav:
            export_info = self.export_audio(
                output_path=output_master_wav, export_stems=export_stems, loudness_standard=loudness_standard
            )

        return {
            "scene": scene_info,
            "preset": preset,
            "input_actions_count": len(detected_acts),
            "micro_layered_events_count": len(generated_events),
            "source_routing_summary": routing_counts,
            "fallback_notes": fallback_notes,
            "env_interactions_added": env_interactions_added,
            "sync_summary": sync_info,
            "mix_summary": mix_info,
            "qa_and_repair": repair_info,
            "export_summary": export_info,
        }

    # ------------------------------------------------------------------------
    # 内部辅助方法：资产注册与 WAV 编码写入
    # ------------------------------------------------------------------------

    def _register_sound_event_and_asset(
        self,
        stereo_buf: np.ndarray,
        event_type: str,
        track_name: str,
        action_id: str,
        sync_timestamp: float,
        intensity: float,
        material: str,
        velocity: float,
        direction: str,
        spatial_pos: Dict[str, float],
        sound_layers: List[Dict[str, Any]],
        spatial_meta: Dict[str, Any],
        align_transient: bool = True,
        output_wav_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        # 淡入只需防爆音的 16 个采样点（~0.3ms）：旧版 2ms 淡入会抹掉"开头即撞击"类声音的攻击沿
        fade_in_n = min(16, len(stereo_buf) // 6)
        fade_out_n = min(96, len(stereo_buf) // 6)
        if fade_in_n > 2:
            stereo_buf[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)[:, None]
        if fade_out_n > 4:
            stereo_buf[-fade_out_n:] *= np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)[:, None]
        sync_anchor = spatial_meta.get("source_shaping", {}).get(
            "sync_anchor", SOURCE_CATEGORY_PROFILES[get_source_category(event_type)]["anchor"]
        )

        ev_id = f"snd_{uuid.uuid4().hex[:8]}"
        asset_id = f"ast_{uuid.uuid4().hex[:8]}"
        dur = round(len(stereo_buf) / self.sample_rate, 4)

        wav_path = output_wav_path or os.path.join(self.workspace_dir, f"{ev_id}_{event_type}.wav")
        self._write_wav_file(wav_path, stereo_buf, self.sample_rate, bit_depth=24)

        metrics = DynamicMixingAndLoudness.measure_loudness_and_peaks(stereo_buf, self.sample_rate)
        pos_obj = SpatialPosition(
            x=float(spatial_pos.get("x", 0.0)),
            y=float(spatial_pos.get("y", 0.0)),
            z=float(spatial_pos.get("z", 2.5)),
        )

        start_sample, peak_comp_ms = FrameAccurateSync.compute_sample_accurate_start(
            sync_timestamp, stereo_buf, self.sample_rate, align_transient_peak=align_transient, anchor=sync_anchor
        )
        start_t = round(start_sample / self.sample_rate, 4)

        asset = AudioAsset(
            asset_id=asset_id,
            file_path=os.path.abspath(wav_path),
            sample_rate=self.sample_rate,
            bit_depth=24,
            channels=2,
            duration=dur,
            loudness=metrics["integrated_lufs"],
            peak=metrics["true_peak_dbfs"],
            generation_prompt=f"{event_type} | material={material} | velocity={velocity}m/s | dist={pos_obj.distance:.2f}m",
        )
        event = SoundEvent(
            event_id=ev_id,
            event_type=event_type,
            source_object_id=action_id,
            action_id=action_id,
            start_time=start_t,
            end_time=round(start_t + dur, 4),
            sync_timestamp=round(float(sync_timestamp), 4),
            duration=dur,
            intensity=round(float(intensity), 3),
            material=material,
            velocity=round(float(velocity), 2),
            direction=direction,
            spatial_position=pos_obj.to_dict(),
            distance=round(pos_obj.distance, 3),
            sound_layers=sound_layers,
            generation_status="generated",
            audio_asset_id=asset_id,
            track_name=track_name,
            metadata={
                "spatial_dsp": spatial_meta,
                "sync_anchor": sync_anchor if align_transient else "none",
                "transient_compensation_ms": peak_comp_ms,
            },
        )

        self.audio_assets[asset_id] = asset
        self.sound_events[ev_id] = event
        self.event_buffers[ev_id] = stereo_buf
        self._invalidate_mix()
        return {"sound_event": event.to_dict(), "audio_asset": asset.to_dict()}

    @staticmethod
    def _write_wav_file(file_path: str, stereo_data: np.ndarray, sample_rate: int, bit_depth: int = 24) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        clipped = np.clip(np.nan_to_num(stereo_data, nan=0.0, posinf=0.99, neginf=-0.99), -1.0, 0.999999)
        if clipped.ndim == 1:
            clipped = np.stack([clipped, clipped], axis=-1)

        with wave.open(file_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setframerate(sample_rate)
            if bit_depth == 24:
                wf.setsampwidth(3)
                scaled = np.round(clipped * 8388607.0).astype(np.int32)
                flat = scaled.flatten()
                b0 = (flat & 0xFF).astype(np.uint8)
                b1 = ((flat >> 8) & 0xFF).astype(np.uint8)
                b2 = ((flat >> 16) & 0xFF).astype(np.uint8)
                packed = np.stack([b0, b1, b2], axis=-1).tobytes()
                wf.writeframes(packed)
            else:
                wf.setsampwidth(2)
                pcm16 = np.round(clipped * 32767.0).astype("<i2")
                wf.writeframes(pcm16.tobytes())


# ============================================================================
# 11. Opus 5.5 Tool Use / Function Calling 标准 Schema 与统一调度器 (v2 扩展版)
# ============================================================================

_SPATIAL_POSITION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": "相对于摄像机的三维坐标（米）：x 左负右正，y 下负上正，z 为距离深度",
    "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
}

SCENE_ACTION_ITEM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action_id": {"type": "string", "description": "可选：动作唯一 ID"},
        "action_type": {"type": "string", "enum": [a.value for a in ActionType] + ["cloth_rustle"]},
        "contact_timestamp": {"type": "number", "description": "动作接触/峰值时间点（秒，相对视频开头）"},
        "velocity": {"type": "number", "description": "运动速度 m/s（典型 2~25；爆炸 >=12 为 large）"},
        "weapon_type": {"type": "string", "enum": [w.value for w in WeaponType]},
        "primary_material": {"type": "string", "enum": [m.value for m in MaterialType]},
        "secondary_material": {"type": "string", "enum": [m.value for m in MaterialType]},
        "ground_material": {"type": "string", "enum": [g.value for g in GroundMaterial]},
        "actor_mass_kg": {"type": "number"},
        "spatial_position": _SPATIAL_POSITION_SCHEMA,
        "occluded": {"type": "boolean"},
        "occlusion_factor": {"type": "number", "description": "0.0~0.95"},
        "layers": {"type": "array", "items": {"type": "object"}, "description": "可选：真实 WAV 素材叠层配方（优先于物理拟音）"},
        "ai_stem": {"type": "object", "description": "可选：AI 干声配置对象（provider, prompt, local_wav_path 等）"},
        "track_name": {"type": "string"},
        "sync_anchor": {"type": "string", "enum": ["transient", "peak", "none"]},
        "direction": {"type": "string"},
        "attack_db": {"type": "number"},
        "bus_saturation": {"type": "number"},
        "multiband_amount": {"type": "number"},
    },
    "required": ["action_type", "contact_timestamp"],
}

SCENE_HINT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": "场景环境描述",
    "properties": {
        "environment_type": {"type": "string", "enum": [e.value for e in EnvironmentType]},
        "ground_material": {"type": "string", "enum": [g.value for g in GroundMaterial]},
        "weather": {"type": "string", "description": "如 clear / windy / rain"},
        "camera_distance_m": {"type": "number"},
        "cut_timestamps": {"type": "array", "items": {"type": "number"}, "description": "剪辑切点（秒）"},
    },
}

OPUS_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "soundforge_generate_weapon_sound",
        "description": (
            "根据武器类型、动作阶段、材质、挥动速度、轨迹方向与摄像机空间距离，使用物理声学模型自动合成冷兵器与远程武器音效"
            "（拔剑粘滑刮擦、收剑锁扣、挥剑破风、快速斩击、重劈、刺击、格挡碰撞色散剑鸣、弓箭拉弦吱呀声、箭矢离弦破空、武器掉落多次弹跳），"
            "并对齐画面时间点与双耳 HRTF 空间混响。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "action_type": {
                    "type": "string",
                    "enum": [
                        "draw_weapon", "sheathe_weapon", "swing", "slash",
                        "heavy_chop", "thrust", "parry", "weapon_clash", "weapon_spin",
                        "weapon_drop", "bow_draw", "arrow_release", "throw_object"
                    ],
                    "description": "武器动作类型",
                },
                "weapon_type": {
                    "type": "string",
                    "enum": [
                        "longsword", "greatsword", "shortsword", "dagger", "spear",
                        "polearm", "battleaxe", "warhammer", "bow", "magic_weapon", "scifi_weapon"
                    ],
                    "description": "武器种类（决定长度、刃宽、重量与模态频率）",
                },
                "primary_material": {
                    "type": "string",
                    "enum": ["steel", "iron", "copper", "aluminum", "wood", "stone", "ice", "magic_energy", "scifi_mech"],
                    "description": "武器主材质",
                },
                "secondary_material": {
                    "type": "string",
                    "enum": ["steel", "iron", "copper", "wood", "stone", "glass", "leather", "cloth", "skin", "magic_energy"],
                    "description": "被碰撞目标材质（如钢盾、木盾、岩石、皮甲）",
                },
                "velocity": {"type": "number", "description": "运动速度 (m/s)，影响破风频率与赫兹接触刚度，典型范围 3.0~25.0"},
                "intensity": {"type": "number", "description": "动作力度 (0.0~1.0)"},
                "sync_timestamp": {"type": "number", "description": "画面接触或挥动峰值精确时间点（秒）"},
                "direction": {
                    "type": "string",
                    "enum": ["left_to_right", "right_to_left", "center", "top_to_bottom"],
                    "description": "武器挥动轨迹方向（控制动态声像移动与双耳延迟）",
                },
                "spatial_position": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
                    "description": "相对于摄像机的三维坐标（米），z 为距离深度",
                },
                "environment_type": {
                    "type": "string",
                    "enum": [
                        "small_room", "large_hall", "castle", "underground_cave", "forest",
                        "valley", "city_street", "open_battlefield", "tunnel", "metal_space"
                    ],
                    "description": "空间混响环境类型",
                },
                "occluded": {"type": "boolean", "description": "声源是否被墙壁或障碍物遮挡"},
                "occlusion_factor": {"type": "number", "description": "遮挡系数 (0.0~0.95)"},
                "output_wav_path": {"type": "string", "description": "可选：输出 WAV 文件保存路径"},
            },
            "required": ["action_type", "sync_timestamp"],
        },
    },
    {
        "name": "soundforge_generate_foley",
        "description": (
            "生成人物动作拟音 (Foley) 与身体搏击音效：包含三阶段生物力学脚步声（脚跟触地、足弓承重、前掌蹬地）、"
            "衣物织物/皮甲摩擦声、跳跃落地声以及拳击 (`punch`)、踢击 (`kick`)、身体摔倒 (`body_impact`/`object_fall`)。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "foley_type": {
                    "type": "string",
                    "enum": [
                        "walk", "run", "sprint", "jump", "land", "roll", "dodge",
                        "cloth_rustle", "punch", "kick", "body_impact", "object_fall"
                    ],
                    "description": "脚步、衣物或身体搏击动作类型",
                },
                "ground_material": {
                    "type": "string",
                    "enum": ["stone_slab", "wood_floor", "grass", "sand", "snow", "water", "metal_floor", "mud", "tile", "gravel"],
                    "description": "地面材质",
                },
                "cloth_material": {
                    "type": "string",
                    "enum": ["cloth", "leather", "steel"],
                    "description": "服装材质",
                },
                "has_armor_trim": {"type": "boolean", "description": "是否带有护腕、腰带扣或锁子甲碰撞声"},
                "actor_mass_kg": {"type": "number", "description": "人物重量 (kg)，影响落地与胸腔共鸣低频下潜"},
                "velocity": {"type": "number", "description": "移动或攻击速度 (m/s)"},
                "intensity": {"type": "number", "description": "力度 (0.0~1.0)"},
                "sync_timestamp": {"type": "number", "description": "脚掌触地或拳脚接触时间点（秒）"},
                "spatial_position": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
                },
                "environment_type": {"type": "string"},
                "output_wav_path": {"type": "string"},
            },
            "required": ["foley_type", "sync_timestamp"],
        },
    },
    {
        "name": "soundforge_generate_impact_and_explosion",
        "description": (
            "生成电影级 6 层结构重型冲击 (ImpactCore: 赫兹瞬态/主体/超低频次谐波/碎屑/色散共振/前置反向吸音+冲击波) "
            "或 6 阶段 Friedlander 激波爆炸 (ExplosionEngine: 激波超压撕裂/超音速压力波/布朗轰鸣+先导地震波/坍塌碎屑/空间反射/远场滚雷)。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["impact", "explosion", "shockwave"],
                    "description": "生成模式：impact (重击)、explosion (爆炸) 或 shockwave (冲击波)",
                },
                "primary_material": {"type": "string", "description": "冲击主材质 (如 steel, iron, stone, glass)"},
                "secondary_material": {"type": "string", "description": "被冲击目标材质"},
                "scale": {
                    "type": "string",
                    "enum": ["small", "medium", "large", "massive"],
                    "description": "爆炸或冲击规模",
                },
                "explosion_type": {
                    "type": "string",
                    "enum": ["chemical", "fire", "magic", "shockwave", "structural"],
                    "description": "爆炸能量属性",
                },
                "intensity": {"type": "number", "description": "冲击强度 (0.0~1.0)"},
                "preset": {
                    "type": "string",
                    "enum": [p.value for p in CinematicPreset],
                    "description": "电影声音风格预设",
                },
                "layer_weights": {
                    "type": "object",
                    "description": "可选：6层冲击独立权重调节 (transient, body, sub, debris, resonance, cinematic)",
                },
                "sync_timestamp": {"type": "number", "description": "冲击或爆炸发生的画面帧精确时间点（秒）"},
                "spatial_position": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}},
                },
                "environment_type": {"type": "string"},
                "output_wav_path": {"type": "string"},
            },
            "required": ["mode", "sync_timestamp"],
        },
    },
    {
        "name": "soundforge_generate_energy_fx",
        "description": "生成魔法与科幻能量音效（蓄力攀升 energy_charge、能量爆发 energy_release、光束发射 energy_beam、空间次元斩 spatial_slash）。",
        "input_schema": {
            "type": "object",
            "properties": {
                "fx_type": {
                    "type": "string",
                    "enum": ["energy_charge", "energy_release", "energy_beam", "spatial_slash"],
                },
                "duration": {"type": "number"},
                "intensity": {"type": "number"},
                "sync_timestamp": {"type": "number"},
                "spatial_position": {"type": "object"},
                "environment_type": {"type": "string"},
                "output_wav_path": {"type": "string"},
            },
            "required": ["fx_type", "sync_timestamp"],
        },
    },
    {
        "name": "soundforge_build_sound_prompt",
        "description": "将自然语言画面动作描述转换为结构化专业声音设计参数表与外部 Text-to-Audio 模型提示词。",
        "input_schema": {
            "type": "object",
            "properties": {
                "visual_description": {"type": "string", "description": "画面动作描述，例如：人物高速挥动钢剑从左向右切过空气"},
                "action_type": {"type": "string"},
                "weapon_type": {"type": "string"},
                "primary_material": {"type": "string"},
                "secondary_material": {"type": "string"},
                "velocity": {"type": "number"},
                "direction": {"type": "string"},
                "environment_type": {"type": "string"},
            },
            "required": ["visual_description"],
        },
    },
    {
        "name": "soundforge_match_reference_audio",
        "description": "分析参考 WAV 音效的频谱质心、动态峰值因子与包络特征，反演出匹配的物理合成参数（零波形克隆，100% 版权合规）。",
        "input_schema": {
            "type": "object",
            "properties": {
                "wav_path": {"type": "string", "description": "参考 WAV 文件路径"},
            },
            "required": ["wav_path"],
        },
    },
    {
        "name": "soundforge_validate_and_repair_timeline",
        "description": "运行 SoundQA 14 项音频质量检测（削波、静音、边界爆音、机械重复、时长异常、7频段分布与 ITU-R BS.1770-4 LUFS）并自动热修复。",
        "input_schema": {
            "type": "object",
            "properties": {
                "auto_repair": {"type": "boolean", "description": "是否自动修复检测到的问题"},
            },
        },
    },
    {
        "name": "soundforge_score_complete_scene",
        "description": (
            "一键执行完整电影动作片段的 AI 声音设计与混音：接收动作时间轴列表与场景参数，"
            "自动执行 8 阶段微时序子事件展开、物理音效合成、双耳 HRTF 空间混响、AI 声音导演高潮前微留白、"
            "帧级瞬态同步、频谱选择性闪避混音、SoundQA 质检修复并导出最终 Master WAV 与分轨 Stems。"
            "本工具不读取视频画面：请调用方先观看画面，把每个动作的类型、接触时间点（秒）、速度、材质与位置整理成 actions 列表。"
            "每次调用都是独立的新场景（会清空之前累积的音效）。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "actions": {
                    "type": "array",
                    "description": "场景中的动作事件列表，每项包含 action_type, contact_timestamp, velocity, primary_material, spatial_position 等",
                    "items": SCENE_ACTION_ITEM_SCHEMA,
                },
                "scene_hint": SCENE_HINT_SCHEMA,
                "preset": {
                    "type": "string",
                    "enum": [p.value for p in CinematicPreset],
                    "description": "电影声音预设风格",
                },
                "fps": {"type": "number", "description": "视频帧率 (24/25/30/50/60/120)"},
                "loudness_standard": {
                    "type": "string",
                    "enum": ["YouTube", "Streaming", "Film", "Game", "Broadcast"],
                    "description": "目标响度标准",
                },
                "decompose_action_phases": {
                    "type": "boolean",
                    "description": "是否自动将重击/格挡展开为蓄力衣料摩擦+挥砍破风+接触碰撞多阶段声音簇",
                },
                "enable_propagation_delay": {
                    "type": "boolean",
                    "description": "是否开启真实物理声速传播延迟 (d / 343 m/s)",
                },
                "output_master_wav": {"type": "string", "description": "导出最终混音 Master WAV 路径"},
                "export_stems": {"type": "boolean", "description": "是否同时导出独立分轨 WAV"},
                "sample_vault_dir": {"type": "string", "description": "可选：本地真实 WAV 素材库目录（有匹配素材时优先使用，缺失时自动回退物理拟音）"},
                "custom_ir_wav": {"type": "string", "description": "可选：真实空间脉冲响应 IR WAV 路径"},
                "default_ai_provider": {"type": "string", "description": "可选：默认 AI 干声提供方 (elevenlabs / http_webhook)"},
                "hard_vacuum_ms": {"type": "number", "description": "可选：爆燃前全总线硬静音抽空时长（毫秒，如 70）"},
                "stereo_width": {"type": "number", "description": "可选：800Hz以上中高频 M/S 立体声展宽系数（默认 1.35，范围 0.5~2.2）"},
                "ir_vault_dir": {"type": "string", "description": "可选：真实空间脉冲响应 IR WAV 目录（按 environment_type 自动匹配）"},
                "enable_env_interactions": {"type": "boolean", "description": "可选：是否在强爆燃后自动注入洞顶落石/树叶震颤等环境物理互动微声"},
            },
            "required": ["actions"],
        },
    },
]


_DEFAULT_ENGINE: Optional[SoundForgeEngine] = None


def get_default_engine(workspace_dir: Optional[str] = None) -> SoundForgeEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None or (workspace_dir and _DEFAULT_ENGINE.workspace_dir != os.path.abspath(workspace_dir)):
        _DEFAULT_ENGINE = SoundForgeEngine(workspace_dir=workspace_dir)
    return _DEFAULT_ENGINE


def _dispatch_tool_call_impl(
    tool_name: str,
    tool_input: Dict[str, Any],
    engine: Optional[SoundForgeEngine] = None,
) -> Dict[str, Any]:
    """内部执行层（输入已由 dispatch_tool_call 校验与规范化）"""
    eng = engine or get_default_engine(tool_input.get("workspace_dir"))

    if tool_name in ("soundforge_generate_weapon_sound", "generate_weapon_sound"):
        return eng.generate_weapon_sound(
            action_type=tool_input.get("action_type", ActionType.SLASH.value),
            weapon_type=tool_input.get("weapon_type", WeaponType.LONGSWORD.value),
            primary_material=tool_input.get("primary_material", MaterialType.STEEL.value),
            secondary_material=tool_input.get("secondary_material", MaterialType.STEEL.value),
            velocity=float(tool_input.get("velocity", 12.0)),
            intensity=float(tool_input.get("intensity", 0.90)),
            sync_timestamp=float(tool_input.get("sync_timestamp", 0.50)),
            direction=tool_input.get("direction", "left_to_right"),
            spatial_position=tool_input.get("spatial_position"),
            environment_type=tool_input.get("environment_type"),
            occluded=bool(tool_input.get("occluded", False)),
            occlusion_factor=float(tool_input.get("occlusion_factor", 0.0)),
            output_wav_path=tool_input.get("output_wav_path"),
        )

    if tool_name in ("soundforge_generate_foley", "generate_foley"):
        return eng.generate_foley(
            foley_type=tool_input.get("foley_type", ActionType.WALK.value),
            ground_material=tool_input.get("ground_material", GroundMaterial.STONE_SLAB.value),
            cloth_material=tool_input.get("cloth_material", MaterialType.CLOTH.value),
            has_armor_trim=bool(tool_input.get("has_armor_trim", False)),
            actor_mass_kg=float(tool_input.get("actor_mass_kg", 75.0)),
            velocity=float(tool_input.get("velocity", 2.5)),
            intensity=float(tool_input.get("intensity", 0.75)),
            sync_timestamp=float(tool_input.get("sync_timestamp", 0.50)),
            spatial_position=tool_input.get("spatial_position"),
            environment_type=tool_input.get("environment_type"),
            occluded=bool(tool_input.get("occluded", False)),
            occlusion_factor=float(tool_input.get("occlusion_factor", 0.0)),
            output_wav_path=tool_input.get("output_wav_path"),
        )

    if tool_name in ("soundforge_generate_impact_and_explosion", "generate_impact", "generate_explosion"):
        mode = tool_input.get("mode", "explosion" if tool_name == "generate_explosion" else "impact")
        if mode in ("explosion", "shockwave"):
            return eng.generate_explosion(
                scale=tool_input.get("scale", "large"),
                explosion_type="shockwave" if mode == "shockwave" else tool_input.get("explosion_type", "chemical"),
                intensity=float(tool_input.get("intensity", 0.95)),
                sync_timestamp=float(tool_input.get("sync_timestamp", 1.0)),
                spatial_position=tool_input.get("spatial_position"),
                environment_type=tool_input.get("environment_type"),
                occluded=bool(tool_input.get("occluded", False)),
                occlusion_factor=float(tool_input.get("occlusion_factor", 0.0)),
                output_wav_path=tool_input.get("output_wav_path"),
            )
        return eng.generate_impact(
            primary_material=tool_input.get("primary_material", MaterialType.STEEL.value),
            secondary_material=tool_input.get("secondary_material", MaterialType.STONE.value),
            intensity=float(tool_input.get("intensity", 0.90)),
            preset=tool_input.get("preset"),
            sync_timestamp=float(tool_input.get("sync_timestamp", 1.0)),
            spatial_position=tool_input.get("spatial_position"),
            environment_type=tool_input.get("environment_type"),
            occluded=bool(tool_input.get("occluded", False)),
            occlusion_factor=float(tool_input.get("occlusion_factor", 0.0)),
            layer_weights=tool_input.get("layer_weights"),
            output_wav_path=tool_input.get("output_wav_path"),
        )

    if tool_name == "soundforge_generate_energy_fx":
        fx_type = tool_input.get("fx_type", ActionType.ENERGY_RELEASE.value)
        dur = float(tool_input.get("duration", 0.85))
        intensity = float(tool_input.get("intensity", 0.88))
        ts = float(tool_input.get("sync_timestamp", 1.0))
        pos = tool_input.get("spatial_position") or {"x": 0.0, "y": 0.0, "z": 2.5}
        env = tool_input.get("environment_type") or EnvironmentType.CASTLE.value
        mono, layers = eng.energy_engine.synthesize_energy_fx(
            fx_type=fx_type, duration=dur, intensity=intensity, sample_rate=eng.sample_rate, variation_idx=len(eng.sound_events)
        )
        stereo, sp_meta = eng._spatialize_source(
            fx_type, mono, intensity=intensity, variation_idx=len(eng.sound_events),
            spatial_pos=pos, direction="center", environment_type=env,
        )
        return eng._register_sound_event_and_asset(
            stereo_buf=stereo,
            event_type=fx_type,
            track_name=TrackType.MAGIC.value,
            action_id="energy_fx_act",
            sync_timestamp=ts,
            intensity=intensity,
            material=MaterialType.MAGIC_ENERGY.value,
            velocity=15.0,
            direction="center",
            spatial_pos=pos,
            sound_layers=layers,
            spatial_meta=sp_meta,
            output_wav_path=tool_input.get("output_wav_path"),
        )

    if tool_name == "soundforge_build_sound_prompt":
        return eng.prompt_engine.build_structured_prompt(
            visual_description=tool_input["visual_description"],
            action_type=tool_input.get("action_type", ActionType.SLASH.value),
            weapon_type=tool_input.get("weapon_type", WeaponType.LONGSWORD.value),
            primary_material=tool_input.get("primary_material", MaterialType.STEEL.value),
            secondary_material=tool_input.get("secondary_material", MaterialType.STEEL.value),
            velocity=float(tool_input.get("velocity", 12.0)),
            direction=tool_input.get("direction", "left_to_right"),
            environment_type=tool_input.get("environment_type", EnvironmentType.CASTLE.value),
        )

    if tool_name == "soundforge_match_reference_audio":
        return eng.reference_matcher.analyze_reference_wav(tool_input["wav_path"])

    if tool_name == "soundforge_validate_and_repair_timeline":
        if not eng.sound_events:
            raise ToolInputError(
                "当前会话中还没有任何已生成的音效事件，无法质检。",
                hint="先在同一进程内调用 soundforge_generate_* 工具；soundforge_score_complete_scene 已内置质检修复。",
            )
        if bool(tool_input.get("auto_repair", True)):
            return eng.repair_audio()
        return eng.validate_audio()

    if tool_name in ("soundforge_score_complete_scene", "analyze_video"):
        return eng.analyze_and_score_complete_scene(
            actions=tool_input.get("actions", []),
            scene_hint=tool_input.get("scene_hint"),
            preset=tool_input.get("preset", CinematicPreset.HOLLYWOOD_ACTION.value),
            fps=float(tool_input.get("fps", 24.0)),
            loudness_standard=tool_input.get("loudness_standard", LoudnessStandard.FILM.value),
            decompose_action_phases=bool(tool_input.get("decompose_action_phases", True)),
            enable_propagation_delay=bool(tool_input.get("enable_propagation_delay", False)),
            output_master_wav=tool_input.get("output_master_wav"),
            export_stems=bool(tool_input.get("export_stems", False)),
            sample_vault_dir=tool_input.get("sample_vault_dir"),
            custom_ir_wav=tool_input.get("custom_ir_wav"),
            default_ai_provider=tool_input.get("default_ai_provider"),
            hard_vacuum_ms=float(tool_input.get("hard_vacuum_ms", 0.0)),
            stereo_width=float(tool_input.get("stereo_width", 1.35)),
            ir_vault_dir=tool_input.get("ir_vault_dir"),
            enable_env_interactions=bool(tool_input.get("enable_env_interactions", False)),
        )

    if tool_name == "detect_scene":
        return eng.detect_scene(video_path=tool_input.get("video_path"), scene_hint=tool_input.get("scene_hint"))
    if tool_name == "detect_actions":
        return {"actions": eng.detect_actions(
            video_path=tool_input.get("video_path"),
            fps=float(tool_input.get("fps", 24.0)),
            annotated_actions=tool_input.get("annotated_actions"),
        )}
    if tool_name == "detect_materials":
        return eng.detect_materials(
            primary_material=tool_input.get("primary_material", "steel"),
            secondary_material=tool_input.get("secondary_material", "steel"),
        )
    if tool_name == "synchronize_audio":
        return eng.synchronize_audio(total_duration_s=tool_input.get("total_duration_s"))
    if tool_name == "mix_audio_tracks":
        return eng.mix_audio_tracks(loudness_standard=tool_input.get("loudness_standard"))
    if tool_name == "validate_audio":
        return eng.validate_audio()
    if tool_name == "repair_audio":
        return eng.repair_audio()
    if tool_name == "export_audio":
        return eng.export_audio(
            output_path=tool_input["output_path"],
            export_stems=bool(tool_input.get("export_stems", False)),
            bit_depth=int(tool_input.get("bit_depth", 24)),
            loudness_standard=tool_input.get("loudness_standard"),
        )

    if tool_name == "soundforge_reset_session":
        return eng.reset_session()

    if tool_name == "soundforge_list_options":
        return get_allowed_options()

    if tool_name == "soundforge_inspect_sample_vault":
        return eng.inspect_sample_vault(tool_input["vault_dir"])

    if tool_name == "soundforge_render_door_sfx":
        return eng.render_door_sfx(
            action=tool_input.get("action", "open"),
            output_wav=tool_input["output_wav"],
            material=tool_input.get("material", "wood"),
            vault_dir=tool_input.get("vault_dir"),
        )

    if tool_name == "soundforge_render_ui_sound_kit":
        return eng.render_ui_sound_kit(
            output_dir=tool_input["output_dir"],
            style=tool_input.get("style", "minimal_glass_wood"),
            events=tool_input.get("events"),
            vault_dir=tool_input.get("vault_dir"),
        )

    if tool_name == "soundforge_auto_game_sfx":
        return eng.auto_game_sfx(
            requests=tool_input["requests"],
            output_dir=tool_input["output_dir"],
            ui_style=tool_input.get("ui_style", "minimal_glass_wood"),
            vault_dir=tool_input.get("vault_dir"),
        )

    if tool_name == "soundforge_fetch_open_real_foley":
        return eng.fetch_open_real_foley(
            slot_or_query=tool_input["slot_or_query"],
            vault_dir=tool_input.get("vault_dir"),
            limit=int(tool_input.get("limit", 4)),
        )

    if tool_name == "soundforge_render_real_footsteps":
        return eng.render_real_footsteps(
            surface=tool_input["surface"],
            output_wav=tool_input["output_wav"],
            vault_dir=tool_input.get("vault_dir"),
            n_steps=int(tool_input.get("n_steps", 6)),
            ms_width=tool_input.get("ms_width"),
            target_peak_db=float(tool_input.get("target_peak_db", -1.5)),
        )

    if tool_name == "soundforge_bootstrap_vault_layout":
        return eng.bootstrap_vault_layout(tool_input["base_dir"])

    if tool_name == "soundforge_render_cinematic_recipe":
        return eng.render_cinematic_recipe(
            recipe_name=tool_input.get("recipe_name", "dragon_breath"),
            output_master_wav=tool_input.get("output_master_wav"),
            sample_vault_dir=tool_input.get("sample_vault_dir"),
            ir_vault_dir=tool_input.get("ir_vault_dir"),
            custom_ir_wav=tool_input.get("custom_ir_wav"),
            environment_type=tool_input.get("environment_type"),
            hard_vacuum_ms=float(tool_input.get("hard_vacuum_ms", 75.0)),
            stereo_width=float(tool_input.get("stereo_width", 1.50)),
            loudness_standard=tool_input.get("loudness_standard", LoudnessStandard.YOUTUBE.value),
            enable_env_interactions=bool(tool_input.get("enable_env_interactions", True)),
            export_stems=bool(tool_input.get("export_stems", False)),
        )

    if tool_name == "soundforge_load_and_layer_samples":
        return eng.generate_layered_samples(
            event_type=tool_input["event_type"],
            layers=tool_input["layers"],
            sync_timestamp=float(tool_input.get("sync_timestamp", 0.5)),
            track_name=tool_input.get("track_name", TrackType.CINEMATIC_FX.value),
            sync_anchor=tool_input.get("sync_anchor", "transient"),
            intensity=float(tool_input.get("intensity", 0.90)),
            direction=tool_input.get("direction", "center"),
            spatial_position=tool_input.get("spatial_position"),
            environment_type=tool_input.get("environment_type"),
            custom_ir_wav=tool_input.get("custom_ir_wav"),
            attack_db=float(tool_input.get("attack_db", 2.5)),
            bus_saturation=float(tool_input.get("bus_saturation", 0.55)),
            multiband_amount=float(tool_input.get("multiband_amount", 0.35)),
            output_wav_path=tool_input.get("output_wav_path"),
        )

    if tool_name == "soundforge_ingest_ai_stem":
        return eng.ingest_ai_stem(
            event_type=tool_input["event_type"],
            provider=tool_input["provider"],
            sync_timestamp=float(tool_input.get("sync_timestamp", 0.5)),
            prompt=tool_input.get("prompt", ""),
            duration_s=float(tool_input.get("duration_s", 3.0)),
            local_wav_path=tool_input.get("local_wav_path"),
            endpoint_url=tool_input.get("endpoint_url"),
            track_name=tool_input.get("track_name", TrackType.CINEMATIC_FX.value),
            sync_anchor=tool_input.get("sync_anchor", "transient"),
            intensity=float(tool_input.get("intensity", 0.90)),
            pitch_semitones=float(tool_input.get("pitch_semitones", 0.0)),
            time_stretch=float(tool_input.get("time_stretch", 1.0)),
            gain_db=float(tool_input.get("gain_db", 0.0)),
            spatial_position=tool_input.get("spatial_position"),
            direction=tool_input.get("direction", "center"),
            environment_type=tool_input.get("environment_type"),
            custom_ir_wav=tool_input.get("custom_ir_wav"),
            output_wav_path=tool_input.get("output_wav_path"),
        )

    if tool_name == "soundforge_mix_and_export":
        if not eng.sound_events:
            raise ToolInputError(
                "当前会话中还没有任何已生成的音效事件，无法混音导出。",
                hint=(
                    "先在同一进程内调用 soundforge_generate_* 工具生成音效；"
                    "如果是命令行（每次调用都是新进程）模式，请改用 soundforge_score_complete_scene 一次性完成。"
                ),
            )
        sync_info = eng.synchronize_audio(total_duration_s=tool_input.get("total_duration_s"))
        mix_info = eng.mix_audio_tracks(loudness_standard=tool_input.get("loudness_standard"))
        qa_info = eng.repair_audio() if bool(tool_input.get("auto_repair", True)) else eng.validate_audio()
        export_info = eng.export_audio(
            output_path=tool_input["output_master_wav"],
            export_stems=bool(tool_input.get("export_stems", False)),
            bit_depth=int(tool_input.get("bit_depth", 24)),
            loudness_standard=tool_input.get("loudness_standard"),
        )
        return {
            "sync_summary": {k: v for k, v in sync_info.items() if k != "sync_report"},
            "mix_summary": mix_info,
            "qa_and_repair": qa_info,
            "export_summary": export_info,
        }

    raise ToolInputError(
        f"未知的工具名：{tool_name}",
        field="tool_name",
        value=tool_name,
        allowed_values=sorted(TOOL_NAME_ALIASES.keys() | {t["name"] for t in OPUS_TOOLS_SCHEMA}),
    )


# ============================================================================
# 11.5 输入校验、结构化错误与新增会话工具 (Opus-facing validation layer)
# ============================================================================

class ToolInputError(ValueError):
    """面向调用方（Opus）的可纠正输入错误：携带字段名、非法值、允许值与修正提示"""

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        value: Any = None,
        allowed_values: Optional[List[Any]] = None,
        hint: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        self.value = value
        self.allowed_values = allowed_values
        self.hint = hint

    def to_dict(self) -> Dict[str, Any]:
        err: Dict[str, Any] = {"type": "invalid_input", "message": self.message}
        if self.field is not None:
            err["field"] = self.field
        if self.value is not None:
            err["value"] = self.value
        if self.allowed_values is not None:
            err["allowed_values"] = self.allowed_values
        if self.hint:
            err["hint"] = self.hint
        return err


OPUS_TOOLS_SCHEMA.extend([
    {
        "name": "soundforge_list_options",
        "description": "列出所有参数的合法取值（动作类型、武器、材质、地面、环境、预设、响度标准等）。不确定某个取值是否支持时先调用它。",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "soundforge_reset_session",
        "description": "清空当前会话中已生成的全部音效事件、分轨与母带。在同一进程内开始制作新片段前调用。",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "soundforge_mix_and_export",
        "description": (
            "把本会话中之前用 soundforge_generate_* 生成的所有音效按时间轴同步、混音、质检修复并导出 Master WAV。"
            "仅在同一进程内连续调用时有效（Python 宿主 / Tool Use 模式）；命令行每次调用都是新进程，"
            "请改用 soundforge_score_complete_scene 一次性完成。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "output_master_wav": {"type": "string", "description": "导出 Master WAV 路径（.wav）"},
                "export_stems": {"type": "boolean"},
                "loudness_standard": {"type": "string", "enum": [s.value for s in LoudnessStandard]},
                "bit_depth": {"type": "integer", "enum": [16, 24]},
                "auto_repair": {"type": "boolean"},
                "total_duration_s": {"type": "number", "description": "可选：时间轴总时长（秒）"},
            },
            "required": ["output_master_wav"],
        },
    },
    {
        "name": "soundforge_inspect_sample_vault",
        "description": "扫描本地真实 WAV 音效素材库目录，返回所有素材的时长、频谱质心与绝对路径，并设为默认素材库供自动匹配。",
        "input_schema": {
            "type": "object",
            "properties": {"vault_dir": {"type": "string", "description": "本地 WAV 素材库目录路径"}},
            "required": ["vault_dir"],
        },
    },
    {
        "name": "soundforge_load_and_layer_samples",
        "description": "加载一个或多个真实 WAV 采样素材执行毫秒级叠层、半音变调、变速、倒放、EQ 与电影后期塑形，再送入 3D 空间与混音管线。",
        "input_schema": {
            "type": "object",
            "properties": {
                "event_type": {"type": "string"},
                "sync_timestamp": {"type": "number"},
                "layers": {"type": "array", "items": {"type": "object"}},
                "track_name": {"type": "string", "enum": [t.value for t in TrackType]},
                "sync_anchor": {"type": "string", "enum": ["transient", "peak", "none"]},
                "intensity": {"type": "number"},
                "direction": {"type": "string", "enum": ["center", "left_to_right", "right_to_left"]},
                "spatial_position": _SPATIAL_POSITION_SCHEMA,
                "environment_type": {"type": "string", "enum": [e.value for e in EnvironmentType]},
                "custom_ir_wav": {"type": "string"},
                "attack_db": {"type": "number"},
                "bus_saturation": {"type": "number"},
                "multiband_amount": {"type": "number"},
                "output_wav_path": {"type": "string"},
            },
            "required": ["event_type", "sync_timestamp", "layers"],
        },
    },
    {
        "name": "soundforge_ingest_ai_stem",
        "description": "接入外部 AI 音效模型干声（local_wav / elevenlabs / http_webhook），按 Prompt 自动缓存并送入 3D 空间与电影混音管线。",
        "input_schema": {
            "type": "object",
            "properties": {
                "event_type": {"type": "string"},
                "provider": {"type": "string", "enum": ["local_wav", "elevenlabs", "http_webhook"]},
                "sync_timestamp": {"type": "number"},
                "prompt": {"type": "string"},
                "duration_s": {"type": "number"},
                "local_wav_path": {"type": "string"},
                "endpoint_url": {"type": "string"},
                "track_name": {"type": "string", "enum": [t.value for t in TrackType]},
                "sync_anchor": {"type": "string", "enum": ["transient", "peak", "none"]},
                "intensity": {"type": "number"},
                "pitch_semitones": {"type": "number"},
                "time_stretch": {"type": "number"},
                "gain_db": {"type": "number"},
                "spatial_position": _SPATIAL_POSITION_SCHEMA,
                "direction": {"type": "string", "enum": ["center", "left_to_right", "right_to_left"]},
                "environment_type": {"type": "string", "enum": [e.value for e in EnvironmentType]},
                "custom_ir_wav": {"type": "string"},
                "output_wav_path": {"type": "string"},
            },
            "required": ["event_type", "provider", "sync_timestamp"],
        },
    },
    {
        "name": "soundforge_auto_game_sfx",
        "description": "v4.0 游戏全自动配音统一总入口：传入自然语言音效清单（如开门、打开背包界面、点击按钮、碎石路单步变体），自动路由到真录音底座/UI音色家族，输出 <5ms 零延迟切头 WAV、Round-Robin 单步切片包与 sound_bank_manifest.json。",
        "input_schema": {
            "type": "object",
            "properties": {
                "requests": {"type": "array", "items": {"type": "string"}, "description": "自然语言游戏音效需求列表"},
                "output_dir": {"type": "string", "description": "输出目录"},
                "ui_style": {"type": "string", "enum": ["minimal_glass_wood", "scifi_tactile", "fantasy_parchment"]},
                "vault_dir": {"type": "string"},
            },
            "required": ["requests", "output_dir"],
        },
    },
    {
        "name": "soundforge_render_ui_sound_kit",
        "description": "一键生成同族风格一致的游戏 UI 音效 7 件套（hover/click/confirm/cancel/panel_open/panel_close/error），基于真实 CC0 棚录微瞬态并保证 <5ms 零延迟起始手感。",
        "input_schema": {
            "type": "object",
            "properties": {
                "output_dir": {"type": "string"},
                "style": {"type": "string", "enum": ["minimal_glass_wood", "scifi_tactile", "fantasy_parchment"]},
                "events": {"type": "array", "items": {"type": "string"}},
                "vault_dir": {"type": "string"},
            },
            "required": ["output_dir"],
        },
    },
    {
        "name": "soundforge_render_door_sfx",
        "description": "真录音底料驱动的开门/关门/门轴吱呀音效渲染（支持 wood/heavy 材质），自动含门锁咔哒声、室内短早反射与 <5ms 零延迟切头。",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["open", "close", "creak"]},
                "material": {"type": "string", "enum": ["wood", "heavy"]},
                "output_wav": {"type": "string"},
                "vault_dir": {"type": "string"},
            },
            "required": ["output_wav"],
        },
    },
    {
        "name": "soundforge_fetch_open_real_foley",
        "description": "自动拉取开源真实麦克风实录干声（支持内置雪地/碎石/木地板/浅水洼 CC0 棚录与实录库，或自由关键词搜索 Wikimedia Commons 音频）并统一转码缓存为 48kHz 立体声 WAV。",
        "input_schema": {
            "type": "object",
            "properties": {
                "slot_or_query": {"type": "string", "description": "内置槽位名（snow/gravel/wood_floor/puddle）或任意英文音频检索词"},
                "vault_dir": {"type": "string", "description": "本地缓存目录（可选）"},
                "limit": {"type": "integer", "description": "自由搜索时的最大拉取条数（默认 4）"},
            },
            "required": ["slot_or_query"],
        },
    },
    {
        "name": "soundforge_render_real_footsteps",
        "description": "100% 真实麦克风实录底料驱动的脚步声渲染（支持 snow/gravel/wood_floor/puddle）：自动拉取并缓存开源实录干声，经 SoundForge <120Hz 单声道低频锁定、>800Hz M/S 立体声展宽、短早反射与母带峰值控制输出 48kHz WAV。",
        "input_schema": {
            "type": "object",
            "properties": {
                "surface": {"type": "string", "enum": ["snow", "gravel", "wood_floor", "puddle"]},
                "output_wav": {"type": "string"},
                "vault_dir": {"type": "string"},
                "n_steps": {"type": "integer"},
                "ms_width": {"type": "number"},
                "target_peak_db": {"type": "number"},
            },
            "required": ["surface", "output_wav"],
        },
    },
    {
        "name": "soundforge_bootstrap_vault_layout",
        "description": "一键在本地创建标准真录音素材库 (real_sample_vault) 与真实空间 IR 库 (real_ir_vault) 目录骨架，并返回每个槽位推荐放入的真实录音类型。",
        "input_schema": {
            "type": "object",
            "properties": {"base_dir": {"type": "string", "description": "要创建素材库骨架的根目录路径"}},
            "required": ["base_dir"],
        },
    },
    {
        "name": "soundforge_render_cinematic_recipe",
        "description": (
            "一键渲染内置 5 维电影级大招配方（dragon_breath / fire_breath）：自动扫描真录音素材槽位（点火/猛兽低吼/喷气轰鸣/火星/落石）与真实 IR 库，"
            "缺失时无缝回退有机流体/生物干声，全链路启用爆燃前硬静音抽空、钟形动态扫频、120Hz单声道+M/S展宽与洞顶落石环境互动微声。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "recipe_name": {"type": "string", "enum": ["dragon_breath", "fire_breath"]},
                "output_master_wav": {"type": "string"},
                "sample_vault_dir": {"type": "string"},
                "ir_vault_dir": {"type": "string"},
                "custom_ir_wav": {"type": "string"},
                "environment_type": {"type": "string", "enum": [e.value for e in EnvironmentType]},
                "hard_vacuum_ms": {"type": "number"},
                "stereo_width": {"type": "number"},
                "loudness_standard": {"type": "string", "enum": [s.value for s in LoudnessStandard]},
                "enable_env_interactions": {"type": "boolean"},
                "export_stems": {"type": "boolean"},
            },
            "required": ["recipe_name", "output_master_wav"],
        },
    },
])

# 旧名称 / 简写 -> 规范工具名
TOOL_NAME_ALIASES: Dict[str, str] = {
    "generate_weapon_sound": "soundforge_generate_weapon_sound",
    "generate_foley": "soundforge_generate_foley",
    "generate_impact": "soundforge_generate_impact_and_explosion",
    "generate_explosion": "soundforge_generate_impact_and_explosion",
    "analyze_video": "soundforge_score_complete_scene",
}

# 未写入 Schema 的进程内状态型底层接口（不做 Schema 校验，仅供 Python 宿主高级用法）
INTERNAL_ENGINE_TOOLS = {
    "detect_scene", "detect_actions", "detect_materials", "synchronize_audio",
    "mix_audio_tracks", "validate_audio", "repair_audio", "export_audio",
}

_SCENE_ACTION_TYPES = [a.value for a in ActionType] + ["cloth_rustle"]

# 跨工具统一的枚举字段（优先于各 Schema 中较窄的 enum：引擎实际支持全部材质）
_GLOBAL_FIELD_ENUMS: Dict[str, List[str]] = {
    "weapon_type": [w.value for w in WeaponType],
    "primary_material": [m.value for m in MaterialType],
    "secondary_material": [m.value for m in MaterialType],
    "ground_material": [g.value for g in GroundMaterial],
    "environment_type": [e.value for e in EnvironmentType],
    "preset": [p.value for p in CinematicPreset],
    "loudness_standard": [s.value for s in LoudnessStandard],
}

# 数值字段：(最小值, 最大值, 越界策略) —— "clamp" 截断并给出 warning，"error" 直接报错
_NUMERIC_FIELD_RULES: Dict[str, Tuple[float, float, str]] = {
    "velocity": (0.1, 60.0, "clamp"),
    "intensity": (0.0, 1.0, "clamp"),
    "sync_timestamp": (0.0, 3600.0, "error"),
    "contact_timestamp": (0.0, 3600.0, "error"),
    "occlusion_factor": (0.0, 0.95, "clamp"),
    "actor_mass_kg": (10.0, 400.0, "clamp"),
    "duration": (0.05, 30.0, "clamp"),
    "fps": (1.0, 240.0, "error"),
    "total_duration_s": (0.1, 3600.0, "error"),
    "camera_distance_m": (0.1, 1000.0, "clamp"),
}

_BOOL_FIELDS = {
    "occluded", "has_armor_trim", "export_stems", "auto_repair",
    "decompose_action_phases", "enable_propagation_delay",
}

_WAV_OUTPUT_FIELDS = {"output_wav_path", "output_master_wav", "output_path"}


def get_allowed_options() -> Dict[str, Any]:
    """所有参数的合法取值一览（供 soundforge_list_options 返回）"""
    schema_by_name = {t["name"]: t["input_schema"].get("properties", {}) for t in OPUS_TOOLS_SCHEMA}
    return {
        "scene_action_types": _SCENE_ACTION_TYPES,
        "weapon_action_types": schema_by_name["soundforge_generate_weapon_sound"]["action_type"]["enum"],
        "foley_types": schema_by_name["soundforge_generate_foley"]["foley_type"]["enum"],
        "energy_fx_types": schema_by_name["soundforge_generate_energy_fx"]["fx_type"]["enum"],
        "impact_modes": schema_by_name["soundforge_generate_impact_and_explosion"]["mode"]["enum"],
        "explosion_scales": schema_by_name["soundforge_generate_impact_and_explosion"]["scale"]["enum"],
        "explosion_types": schema_by_name["soundforge_generate_impact_and_explosion"]["explosion_type"]["enum"],
        "directions": schema_by_name["soundforge_generate_weapon_sound"]["direction"]["enum"],
        "cloth_materials": schema_by_name["soundforge_generate_foley"]["cloth_material"]["enum"],
        "weapon_types": _GLOBAL_FIELD_ENUMS["weapon_type"],
        "materials": _GLOBAL_FIELD_ENUMS["primary_material"],
        "ground_materials": _GLOBAL_FIELD_ENUMS["ground_material"],
        "environment_types": _GLOBAL_FIELD_ENUMS["environment_type"],
        "presets": _GLOBAL_FIELD_ENUMS["preset"],
        "loudness_standards": _GLOBAL_FIELD_ENUMS["loudness_standard"],
        "numeric_ranges": {k: {"min": lo, "max": hi, "out_of_range": mode} for k, (lo, hi, mode) in _NUMERIC_FIELD_RULES.items()},
    }


def _norm_token(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _coerce_enum(field_path: str, value: Any, allowed: List[Any]) -> Any:
    if isinstance(value, str):
        token = _norm_token(value)
        for candidate in allowed:
            if _norm_token(candidate) == token:
                return candidate
    elif value in allowed:
        return value
    raise ToolInputError(
        f"字段 {field_path} 的取值 {value!r} 不受支持。",
        field=field_path,
        value=value,
        allowed_values=list(allowed),
        hint="请从 allowed_values 中选择最接近的取值后重试。",
    )


def _coerce_number(field_path: str, value: Any, warnings: List[str], rule_key: Optional[str] = None) -> float:
    if isinstance(value, bool):
        raise ToolInputError(f"字段 {field_path} 需要数字，收到布尔值。", field=field_path, value=value)
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ToolInputError(
            f"字段 {field_path} 需要数字，收到 {value!r}。",
            field=field_path,
            value=value,
            hint="请传入数值（例如 12.0），不要传文字描述。",
        ) from None
    if not math.isfinite(num):
        raise ToolInputError(f"字段 {field_path} 不能是 NaN 或无穷大。", field=field_path, value=str(value))
    rule = _NUMERIC_FIELD_RULES.get(rule_key or field_path.rsplit(".", 1)[-1])
    if rule:
        lo, hi, mode = rule
        if num < lo or num > hi:
            if mode == "error":
                raise ToolInputError(
                    f"字段 {field_path} 的取值 {num} 超出允许范围 [{lo}, {hi}]。",
                    field=field_path,
                    value=num,
                    hint=f"请传入 {lo} ~ {hi} 之间的值。",
                )
            clamped = min(hi, max(lo, num))
            warnings.append(f"{field_path}={num} 超出范围 [{lo}, {hi}]，已截断为 {clamped}")
            num = clamped
    return num


def _coerce_bool(field_path: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "yes", "no", "1", "0"):
        return value.strip().lower() in ("true", "yes", "1")
    raise ToolInputError(f"字段 {field_path} 需要布尔值 true/false，收到 {value!r}。", field=field_path, value=value)


def _coerce_position(field_path: str, value: Any, warnings: List[str]) -> Dict[str, float]:
    if not isinstance(value, dict):
        raise ToolInputError(
            f"字段 {field_path} 需要对象 {{\"x\": 数字, \"y\": 数字, \"z\": 数字}}。",
            field=field_path,
            value=value,
        )
    unknown = [k for k in value if k not in ("x", "y", "z")]
    if unknown:
        warnings.append(f"{field_path} 中的未知字段 {unknown} 已忽略")
    return {axis: _coerce_number(f"{field_path}.{axis}", value.get(axis, 0.0), warnings) for axis in ("x", "y", "z")}


def _coerce_field(field_path: str, key: str, value: Any, prop_schema: Dict[str, Any], warnings: List[str]) -> Any:
    """按字段名规则 + Schema 声明对单个字段做校验与规范化"""
    if key in _BOOL_FIELDS:
        return _coerce_bool(field_path, value)
    if key == "spatial_position":
        return _coerce_position(field_path, value, warnings)
    if key == "bit_depth":
        if value in (16, 24, "16", "24"):
            return int(value)
        raise ToolInputError("bit_depth 只支持 16 或 24。", field=field_path, value=value, allowed_values=[16, 24])
    if key in _GLOBAL_FIELD_ENUMS:
        return _coerce_enum(field_path, value, _GLOBAL_FIELD_ENUMS[key])
    if "enum" in prop_schema:
        return _coerce_enum(field_path, value, prop_schema["enum"])
    if key in _NUMERIC_FIELD_RULES or prop_schema.get("type") in ("number", "integer"):
        return _coerce_number(field_path, value, warnings, rule_key=key)
    if key == "layer_weights":
        if not isinstance(value, dict):
            raise ToolInputError("layer_weights 需要对象，例如 {\"sub\": 1.2}。", field=field_path, value=value)
        allowed_layers = ["transient", "body", "sub", "debris", "resonance", "cinematic"]
        clean: Dict[str, float] = {}
        for lk, lv in value.items():
            if lk not in allowed_layers:
                raise ToolInputError(
                    f"layer_weights 中的层名 {lk!r} 不受支持。",
                    field=f"{field_path}.{lk}",
                    value=lk,
                    allowed_values=allowed_layers,
                )
            clean[lk] = max(0.0, _coerce_number(f"{field_path}.{lk}", lv, warnings))
        return clean
    if prop_schema.get("type") == "string":
        if not isinstance(value, str) or not value.strip():
            raise ToolInputError(f"字段 {field_path} 需要非空字符串。", field=field_path, value=value)
        if key in _WAV_OUTPUT_FIELDS and not value.lower().endswith(".wav"):
            raise ToolInputError(
                f"字段 {field_path} 必须是以 .wav 结尾的文件路径。",
                field=field_path,
                value=value,
                hint="例如 ./output/clash.wav",
            )
        return value
    return value


def _validate_object(
    obj: Dict[str, Any],
    schema: Dict[str, Any],
    path: str,
    warnings: List[str],
    extra_allowed: Tuple[str, ...] = (),
) -> Dict[str, Any]:
    props: Dict[str, Any] = schema.get("properties", {})
    for req in schema.get("required", []):
        if obj.get(req) is None:
            field_path = f"{path}.{req}" if path else req
            raise ToolInputError(f"缺少必填字段 {field_path}。", field=field_path, hint=f"必填字段：{schema.get('required')}")

    clean: Dict[str, Any] = {}
    unknown: List[str] = []
    for key, value in obj.items():
        field_path = f"{path}.{key}" if path else key
        if key not in props and key not in extra_allowed:
            unknown.append(key)
            continue
        if value is None:
            continue
        clean[key] = _coerce_field(field_path, key, value, props.get(key, {}), warnings)
    if unknown:
        where = path or "输入"
        warnings.append(f"{where} 中的未知字段 {unknown} 已忽略（可用字段：{sorted(props)}）")
    return clean


def _validate_scene_actions(actions: Any, warnings: List[str]) -> List[Dict[str, Any]]:
    if not isinstance(actions, list) or not actions:
        raise ToolInputError(
            "actions 必须是非空数组，每项是一个动作对象。",
            field="actions",
            hint='例如 [{"action_type": "slash", "contact_timestamp": 0.8, "velocity": 14}]',
        )
    clean_actions: List[Dict[str, Any]] = []
    for idx, act in enumerate(actions):
        path = f"actions[{idx}]"
        if not isinstance(act, dict):
            raise ToolInputError(f"{path} 必须是对象。", field=path, value=act)
        # 动作对象允许携带调用方自定义的附加字段（如注释），只校验已知字段
        known = {k: v for k, v in act.items() if k in SCENE_ACTION_ITEM_SCHEMA["properties"]}
        extra = [k for k in act if k not in known]
        clean = _validate_object(known, SCENE_ACTION_ITEM_SCHEMA, path, warnings)
        if extra:
            warnings.append(f"{path} 中的未知字段 {extra} 已忽略")
        clean_actions.append(clean)
    return clean_actions


def validate_tool_input(tool_name: str, tool_input: Dict[str, Any]) -> Tuple[str, Dict[str, Any], List[str]]:
    """校验并规范化工具输入，返回 (规范工具名, 清洗后的输入, warnings)"""
    warnings: List[str] = []
    if not isinstance(tool_input, dict):
        raise ToolInputError("tool_input 必须是 JSON 对象。", value=str(type(tool_input).__name__))

    canonical = TOOL_NAME_ALIASES.get(tool_name, tool_name)
    data = dict(tool_input)
    if tool_name == "generate_explosion":
        data.setdefault("mode", "explosion")
    elif tool_name == "generate_impact":
        data.setdefault("mode", "impact")

    if canonical in INTERNAL_ENGINE_TOOLS:
        return canonical, data, warnings

    schema_map = {t["name"]: t["input_schema"] for t in OPUS_TOOLS_SCHEMA}
    if canonical not in schema_map:
        raise ToolInputError(
            f"未知的工具名：{tool_name}",
            field="tool_name",
            value=tool_name,
            allowed_values=sorted(schema_map),
        )
    schema = schema_map[canonical]

    if canonical == "soundforge_score_complete_scene":
        actions = data.pop("actions", None)
        hint_obj = data.pop("scene_hint", None)
        top_schema = dict(schema, required=[r for r in schema.get("required", []) if r != "actions"])
        clean = _validate_object(data, top_schema, "", warnings, extra_allowed=("workspace_dir",))
        clean["actions"] = _validate_scene_actions(actions, warnings)
        if hint_obj is not None:
            if not isinstance(hint_obj, dict):
                raise ToolInputError("scene_hint 必须是对象。", field="scene_hint", value=hint_obj)
            hint_props = SCENE_HINT_SCHEMA["properties"]
            clean_hint = {k: v for k, v in hint_obj.items() if k not in hint_props}  # 保留引擎可用的其它提示字段
            clean_hint.update(_validate_object({k: v for k, v in hint_obj.items() if k in hint_props}, SCENE_HINT_SCHEMA, "scene_hint", warnings))
            clean["scene_hint"] = clean_hint
        return canonical, clean, warnings

    clean = _validate_object(data, schema, "", warnings, extra_allowed=("workspace_dir",))

    if canonical == "soundforge_match_reference_audio" and not os.path.isfile(clean["wav_path"]):
        raise ToolInputError(
            f"参考音频文件不存在：{clean['wav_path']}",
            field="wav_path",
            value=clean["wav_path"],
            hint="请传入真实存在的 .wav 文件的完整路径。",
        )
    return canonical, clean, warnings


def _to_jsonable(obj: Any) -> Any:
    """把 numpy 标量/数组、Enum、dataclass 等递归转换为可 JSON 序列化的结构"""
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def dispatch_tool_call(
    tool_name: str,
    tool_input: Optional[Dict[str, Any]] = None,
    engine: Optional[SoundForgeEngine] = None,
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """
    Opus 5.5 统一工具调用入口。

    始终返回 JSON 可序列化的 dict：
      成功：{"ok": true, "tool": <规范工具名>, ...结果字段, "warnings": [...]?}
      失败：{"ok": false, "tool": <工具名>, "error": {"type", "message", "field"?, "allowed_values"?, "hint"?}}
    raise_on_error=True 时改为抛出异常（便于 Python 宿主调试）。
    """
    tool_input = {} if tool_input is None else tool_input
    try:
        canonical, clean_input, warnings = validate_tool_input(tool_name, tool_input)
        raw = _dispatch_tool_call_impl(canonical, clean_input, engine=engine)
        payload = _to_jsonable(raw if isinstance(raw, dict) else {"result": raw})
        out: Dict[str, Any] = {"ok": True, "tool": canonical}
        out.update(payload)
        if warnings:
            out["warnings"] = warnings
        return out
    except ToolInputError as exc:
        if raise_on_error:
            raise
        return {"ok": False, "tool": tool_name, "error": _to_jsonable(exc.to_dict())}
    except Exception as exc:  # noqa: BLE001 — 工具边界：任何内部异常都转成结构化错误返回给模型
        if raise_on_error:
            raise
        logger.exception("SoundForge 工具 %s 执行失败", tool_name)
        return {
            "ok": False,
            "tool": tool_name,
            "error": {
                "type": "internal_error",
                "exception": type(exc).__name__,
                "message": str(exc),
                "hint": "这是工具内部错误而非输入错误；可尝试调整参数或换用其它取值，若反复出现请报告。",
            },
        }


# ============================================================================
# 12. 命令行与自检演示入口 (CLI & Built-in Benchmark Suite)
# ============================================================================

def run_self_test(output_dir: str = "./soundforge_test_out") -> Dict[str, Any]:
    """运行内置完整武侠/动作电影战斗场景自检：验证刀剑、弓箭、拳脚、脚步、衣物摩擦、落地、金属碰撞、冲击波、爆炸、远近混响与帧级同步"""
    os.makedirs(output_dir, exist_ok=True)
    engine = SoundForgeEngine(workspace_dir=output_dir, sample_rate=48000)

    demo_actions = [
        {
            "action_id": "act_01_draw",
            "action_type": "draw_weapon",
            "weapon_type": "longsword",
            "primary_material": "steel",
            "secondary_material": "leather",
            "velocity": 6.5,
            "contact_timestamp": 0.25,
            "spatial_position": {"x": -0.8, "y": 0.2, "z": 1.8},
        },
        {
            "action_id": "act_02_sprint_step1",
            "action_type": "sprint",
            "ground_material": "stone_slab",
            "actor_mass_kg": 78.0,
            "velocity": 6.0,
            "contact_timestamp": 0.65,
            "spatial_position": {"x": -0.4, "y": -0.9, "z": 2.2},
        },
        {
            "action_id": "act_03_arrow_shot",
            "action_type": "arrow_release",
            "weapon_type": "bow",
            "primary_material": "wood",
            "velocity": 22.0,
            "contact_timestamp": 1.05,
            "spatial_position": {"x": 1.2, "y": 0.4, "z": 3.5},
        },
        {
            "action_id": "act_04_clash",
            "action_type": "weapon_clash",
            "weapon_type": "greatsword",
            "primary_material": "steel",
            "secondary_material": "iron",
            "velocity": 18.0,
            "contact_timestamp": 1.52,
            "spatial_position": {"x": 0.3, "y": 0.4, "z": 1.5},
        },
        {
            "action_id": "act_05_kick_impact",
            "action_type": "kick",
            "actor_mass_kg": 82.0,
            "velocity": 11.0,
            "contact_timestamp": 1.88,
            "spatial_position": {"x": 0.1, "y": 0.0, "z": 1.7},
        },
        {
            "action_id": "act_06_jump_land_water",
            "action_type": "land",
            "ground_material": "water",
            "actor_mass_kg": 82.0,
            "velocity": 8.5,
            "contact_timestamp": 2.25,
            "spatial_position": {"x": -0.5, "y": -1.0, "z": 3.2},
        },
        {
            "action_id": "act_07_distant_explosion",
            "action_type": "explosion",
            "velocity": 20.0,
            "contact_timestamp": 2.75,
            "spatial_position": {"x": 2.5, "y": 0.5, "z": 14.0},
            "occluded": False,
        },
    ]

    master_wav = os.path.join(output_dir, "soundforge_cinematic_demo_master.wav")
    result = dispatch_tool_call(
        "soundforge_score_complete_scene",
        {
            "actions": demo_actions,
            "scene_hint": {
                "environment_type": "castle",
                "ground_material": "stone_slab",
                "weather": "windy",
                "camera_distance_m": 2.2,
            },
            "preset": "Hollywood Action",
            "fps": 24.0,
            "loudness_standard": "Film",
            "decompose_action_phases": True,
            "enable_propagation_delay": False,
            "output_master_wav": master_wav,
            "export_stems": True,
        },
        engine=engine,
    )
    return result


def _configure_stdio_utf8() -> None:
    """Windows 控制台默认 cp1252/GBK，中文 JSON 输出会崩溃：统一切到 UTF-8"""
    import sys

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def _read_cli_tool_input(args: Any) -> Dict[str, Any]:
    import sys

    if args.input is not None:
        text = args.input
    elif args.input_file is not None:
        if args.input_file == "-":
            text = sys.stdin.read()
        else:
            with open(args.input_file, "r", encoding="utf-8-sig") as fh:
                text = fh.read()
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        text = ""
    text = text.strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolInputError(
            f"输入不是合法 JSON：{exc.msg}（第 {exc.lineno} 行第 {exc.colno} 列）",
            field="tool_input",
            hint="Windows PowerShell 中引号容易被吞，建议把 JSON 写进文件再用 --input-file 传入。",
        ) from None
    if not isinstance(data, dict):
        raise ToolInputError("tool_input 必须是 JSON 对象（{...}）。", field="tool_input")
    return data


def main(argv: Optional[List[str]] = None) -> int:
    """
    命令行入口（每次调用都是独立进程，stdout 只输出一份 JSON，日志走 stderr）：

      python soundforge.py list                                   # 列出工具
      python soundforge.py schema                                 # 打印 Tool Use Schema
      python soundforge.py call soundforge_list_options           # 查看所有合法取值
      python soundforge.py call <tool> --input-file req.json      # 推荐：JSON 写在文件里
      python soundforge.py call <tool> --input '{"fx_type": "energy_beam", "sync_timestamp": 0.5}'
      echo {...} | python soundforge.py call <tool>               # 从 stdin 读取
      python soundforge.py self-test --output-dir ./out

    退出码：0 成功；1 工具返回错误（stdout 中有 error 结构）；2 命令行用法错误。
    """
    import argparse

    _configure_stdio_utf8()
    parser = argparse.ArgumentParser(description="SoundForge v2.1 — Opus 5.5 AI Cinematic Sound Design Tool")
    parser.add_argument("--schema", action="store_true", help="（兼容旧用法）打印 Tool Use Schema")
    parser.add_argument("--self-test", action="store_true", help="（兼容旧用法）运行完整战斗场景自检")
    parser.add_argument("--output-dir", type=str, default="./soundforge_output", help="自检 WAV 输出目录")
    sub = parser.add_subparsers(dest="command")

    p_call = sub.add_parser("call", help="调用一个工具，stdout 输出 JSON 结果")
    p_call.add_argument("tool", help="工具名，例如 soundforge_score_complete_scene")
    src = p_call.add_mutually_exclusive_group()
    src.add_argument("--input", help="JSON 字符串形式的工具输入")
    src.add_argument("--input-file", help="JSON 文件路径（'-' 表示 stdin）")
    p_call.add_argument("--workspace", help="单个音效 WAV 的默认输出目录（默认 ./soundforge_workspace）")
    p_call.add_argument("--compact", action="store_true", help="输出单行 JSON（省 token）")
    p_call.add_argument("--verbose", action="store_true", help="在 stderr 输出 INFO 级日志")

    sub.add_parser("schema", help="打印 Tool Use Schema（JSON）")
    sub.add_parser("list", help="列出可调用的工具")
    p_self = sub.add_parser("self-test", help="运行完整战斗场景自检")
    p_self.add_argument("--output-dir", dest="self_test_output_dir", default=None)

    args = parser.parse_args(argv)

    if args.command == "schema" or (args.command is None and args.schema):
        print(json.dumps(OPUS_TOOLS_SCHEMA, indent=2, ensure_ascii=False))
        return 0

    if args.command == "list":
        tools = [
            {"name": t["name"], "required": t["input_schema"].get("required", []), "description": t["description"]}
            for t in OPUS_TOOLS_SCHEMA
        ]
        print(json.dumps({"tools": tools, "aliases": TOOL_NAME_ALIASES}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "call":
        logger.setLevel(logging.INFO if args.verbose else logging.WARNING)
        try:
            tool_input = _read_cli_tool_input(args)
        except (ToolInputError, OSError) as exc:
            err = exc.to_dict() if isinstance(exc, ToolInputError) else {"type": "io_error", "message": str(exc)}
            print(json.dumps({"ok": False, "tool": args.tool, "error": err}, ensure_ascii=False))
            return 2
        if args.workspace and "workspace_dir" not in tool_input:
            tool_input["workspace_dir"] = args.workspace
        result = dispatch_tool_call(args.tool, tool_input)
        indent = None if args.compact else 2
        print(json.dumps(result, indent=indent, ensure_ascii=False))
        return 0 if result.get("ok") else 1

    # 默认 / self-test
    out_dir = getattr(args, "self_test_output_dir", None) or args.output_dir
    report = run_self_test(output_dir=out_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())