"""
Spatial Angle Modulation (SAM) via pure phase modulation.

Implements the patent equations for SAM:
    S_L(t) = A * sin(2*pi*f_s*t + phi_p*mod(2*pi*f_m*t) + phi_L)
    S_R(t) = A * sin(2*pi*f_s*t + phi_p*mod(2*pi*f_m*t) + phi_R)

Where mod() depends on the path type:
  - open:          sin()      — pendulum-like oscillation (FIG. 6A)
  - closed:        sawtooth   — continuous orbit around the head (FIG. 6B)
  - discontinuous: step       — discrete jumps between positions (FIG. 6C)

The six degrees of freedom are:
  A      — signal amplitude
  f_s    — carrier / emitted tone frequency
  f_m    — modulation frequency (entrainment target)
  phi_p  — peak phase deviation (spatial arc width in radians)
  phi_L  — absolute phase offset for the left channel
  phi_R  — absolute phase offset for the right channel

Unlike traditional binaural beats (limited to ~30 Hz difference frequencies),
SAM can target any frequency including gamma (40-70 Hz) because the perceived
effect comes from phase modulation rather than frequency interference.
"""

import numpy as np

# Valid path types for the modulation waveform
VALID_SAM_PM_PATHS = ['open', 'closed', 'discontinuous']


def _modulation_waveform(mod_phase, path_type, num_steps=4):
    """Compute the modulation waveform from the raw modulation phase.

    Parameters
    ----------
    mod_phase : ndarray
        The raw phase array ``2*pi*f_m*t``.
    path_type : str
        One of ``'open'``, ``'closed'``, ``'discontinuous'``.
    num_steps : int
        Number of discrete positions for the discontinuous path.

    Returns
    -------
    ndarray
        Values in the range [-1, 1] representing the modulation shape.
    """
    if path_type == 'closed':
        # Sawtooth wave: continuous phase ramp in [-1, 1]
        return 2.0 * (mod_phase / (2.0 * np.pi) % 1.0) - 1.0
    elif path_type == 'discontinuous':
        # Quantised sine: snap the sine wave to ``num_steps`` levels
        num_steps = max(2, int(num_steps))
        raw = np.sin(mod_phase)
        return np.round(raw * (num_steps / 2.0)) / (num_steps / 2.0)
    else:
        # Open (default): sinusoidal oscillation
        return np.sin(mod_phase)


def sam_phase_modulation(duration, sample_rate=44100, **params):
    """Spatial Angle Modulation using pure phase modulation.

    Parameters
    ----------
    duration : float
        Length in seconds.
    sample_rate : int
        Sample rate in Hz.
    **params : dict
        amp : float
            Signal amplitude (0.0–1.0). Default 0.7.
        carrierFreq : float
            Carrier / emitted tone frequency in Hz (f_s). Default 300.
        modFreq : float
            Modulation frequency in Hz — the entrainment target (f_m). Default 10.
        peakPhaseDev : float
            Peak phase deviation in radians (phi_p). Controls the width of
            the perceived spatial arc. Anatomically realistic values are
            around 0.55 rad for a 300 Hz carrier, but larger values create
            heightened tremolo effects. Default 1.0.
        phaseOffsetL : float
            Absolute phase offset for the left channel in radians (phi_L).
            Default 0.0.
        phaseOffsetR : float
            Absolute phase offset for the right channel in radians (phi_R).
            Default 1.5708 (pi/2) for lateral movement perception.
        pathType : str
            Perceived sound path shape: ``'open'`` (pendulum), ``'closed'``
            (full orbit), ``'discontinuous'`` (jumping). Default ``'open'``.
        numSteps : int
            Number of discrete positions for discontinuous path. Default 4.
        ampOscDepth : float
            Depth of an optional amplitude tremolo envelope (0.0–1.0). Default 0.0.
        ampOscFreq : float
            Frequency of the amplitude tremolo in Hz. Default 0.0.
        ampOscPhaseOffset : float
            Phase offset of the amplitude tremolo in radians. Default 0.0.

    Returns
    -------
    ndarray
        Stereo audio array of shape ``(N, 2)`` with float32 samples.
    """
    amp = float(params.get('amp', 0.7))
    carrier_freq = float(params.get('carrierFreq', 300.0))
    mod_freq = float(params.get('modFreq', 10.0))
    peak_phase_dev = float(params.get('peakPhaseDev', 1.0))
    phase_offset_l = float(params.get('phaseOffsetL', 0.0))
    phase_offset_r = float(params.get('phaseOffsetR', 1.5708))
    path_type = str(params.get('pathType', 'open')).lower().strip()
    num_steps = int(params.get('numSteps', 4))

    # Optional AM envelope
    am_depth = float(params.get('ampOscDepth', 0.0))
    am_freq = float(params.get('ampOscFreq', 0.0))
    am_phase = float(params.get('ampOscPhaseOffset', 0.0))

    if path_type not in VALID_SAM_PM_PATHS:
        path_type = 'open'

    N = int(duration * sample_rate)
    if N <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    t = np.arange(N, dtype=np.float64) / sample_rate

    # Phase modulation term: phi_p * mod_waveform(2*pi*f_m*t)
    mod_phase = 2.0 * np.pi * mod_freq * t
    mod_term = peak_phase_dev * _modulation_waveform(mod_phase, path_type, num_steps)

    # Carrier phase: 2*pi*f_s*t
    carrier_phase = 2.0 * np.pi * carrier_freq * t

    # Generate left and right channels per the patent equations
    left = amp * np.sin(carrier_phase + mod_term + phase_offset_l)
    right = amp * np.sin(carrier_phase + mod_term + phase_offset_r)

    # Apply optional amplitude modulation envelope
    if am_depth > 0.0 and am_freq > 0.0:
        clamped_depth = min(max(am_depth, 0.0), 1.0)
        am_env = 1.0 - clamped_depth + clamped_depth * np.sin(2.0 * np.pi * am_freq * t + am_phase)
        left *= am_env
        right *= am_env

    stereo = np.column_stack((left, right)).astype(np.float32)
    return stereo


def sam_phase_modulation_transition(duration, sample_rate=44100,
                                    initial_offset=0.0,
                                    transition_duration=None, **params):
    """SAM Phase Modulation with linear parameter transitions.

    All numeric parameters accept ``start*`` / ``end*`` variants that are
    linearly interpolated across the duration.

    Parameters
    ----------
    duration : float
        Length in seconds.
    sample_rate : int
        Sample rate in Hz.
    initial_offset : float
        Reserved for pipeline use.
    transition_duration : float or None
        Reserved for pipeline use.
    **params : dict
        Transition parameters (start/end pairs):
            startAmp / endAmp : float
            startCarrierFreq / endCarrierFreq : float
            startModFreq / endModFreq : float
            startPeakPhaseDev / endPeakPhaseDev : float
            startPhaseOffsetL / endPhaseOffsetL : float
            startPhaseOffsetR / endPhaseOffsetR : float
            pathType : str (not interpolated)
            numSteps : int (not interpolated)
            startAmpOscDepth / endAmpOscDepth : float
            startAmpOscFreq / endAmpOscFreq : float
            startAmpOscPhaseOffset / endAmpOscPhaseOffset : float
            transition_curve : str — reserved for future use

    Returns
    -------
    ndarray
        Stereo audio array of shape ``(N, 2)`` with float32 samples.
    """
    # Unpack start/end values with sensible defaults
    s_amp = float(params.get('startAmp', params.get('amp', 0.7)))
    e_amp = float(params.get('endAmp', s_amp))
    s_cf = float(params.get('startCarrierFreq', params.get('carrierFreq', 300.0)))
    e_cf = float(params.get('endCarrierFreq', s_cf))
    s_mf = float(params.get('startModFreq', params.get('modFreq', 10.0)))
    e_mf = float(params.get('endModFreq', s_mf))
    s_ppd = float(params.get('startPeakPhaseDev', params.get('peakPhaseDev', 1.0)))
    e_ppd = float(params.get('endPeakPhaseDev', s_ppd))
    s_pol = float(params.get('startPhaseOffsetL', params.get('phaseOffsetL', 0.0)))
    e_pol = float(params.get('endPhaseOffsetL', s_pol))
    s_por = float(params.get('startPhaseOffsetR', params.get('phaseOffsetR', 1.5708)))
    e_por = float(params.get('endPhaseOffsetR', s_por))

    path_type = str(params.get('pathType', 'open')).lower().strip()
    num_steps = int(params.get('numSteps', 4))

    s_aod = float(params.get('startAmpOscDepth', params.get('ampOscDepth', 0.0)))
    e_aod = float(params.get('endAmpOscDepth', s_aod))
    s_aof = float(params.get('startAmpOscFreq', params.get('ampOscFreq', 0.0)))
    e_aof = float(params.get('endAmpOscFreq', s_aof))
    s_aop = float(params.get('startAmpOscPhaseOffset', params.get('ampOscPhaseOffset', 0.0)))
    e_aop = float(params.get('endAmpOscPhaseOffset', s_aop))

    if path_type not in VALID_SAM_PM_PATHS:
        path_type = 'open'

    N = int(duration * sample_rate)
    if N <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    t = np.arange(N, dtype=np.float64) / sample_rate
    alpha = np.linspace(0.0, 1.0, N, dtype=np.float64)

    # Interpolate parameters over time
    amp_t = s_amp + (e_amp - s_amp) * alpha
    cf_t = s_cf + (e_cf - s_cf) * alpha
    mf_t = s_mf + (e_mf - s_mf) * alpha
    ppd_t = s_ppd + (e_ppd - s_ppd) * alpha
    pol_t = s_pol + (e_pol - s_pol) * alpha
    por_t = s_por + (e_por - s_por) * alpha

    # Build carrier phase via cumulative integration of instantaneous frequency
    # to avoid discontinuities when carrier freq changes
    dt = 1.0 / sample_rate
    carrier_phase = np.cumsum(2.0 * np.pi * cf_t * dt)

    # Build modulation phase via cumulative integration of mod freq
    mod_phase = np.cumsum(2.0 * np.pi * mf_t * dt)

    # Compute modulation waveform
    mod_waveform = _modulation_waveform(mod_phase, path_type, num_steps)
    mod_term = ppd_t * mod_waveform

    # Generate left and right channels
    left = amp_t * np.sin(carrier_phase + mod_term + pol_t)
    right = amp_t * np.sin(carrier_phase + mod_term + por_t)

    # Apply optional interpolated amplitude modulation envelope
    aod_t = s_aod + (e_aod - s_aod) * alpha
    aof_t = s_aof + (e_aof - s_aof) * alpha
    aop_t = s_aop + (e_aop - s_aop) * alpha

    # Only apply if any AM depth is non-zero
    if s_aod > 0.0 or e_aod > 0.0:
        am_phase = np.cumsum(2.0 * np.pi * aof_t * dt)
        clamped_depth = np.clip(aod_t, 0.0, 1.0)
        am_env = 1.0 - clamped_depth + clamped_depth * np.sin(am_phase + aop_t)
        left *= am_env
        right *= am_env

    stereo = np.column_stack((left, right)).astype(np.float32)
    return stereo
