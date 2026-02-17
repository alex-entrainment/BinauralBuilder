"""Isochronic tone synthesis functions."""

import numpy as np
import numba
from scipy.signal import butter, filtfilt
from .common import (
    trapezoid_envelope_vectorized,
    calculate_transition_alpha,
    skewed_sine_phase,
    _frac,
    generate_pan_envelope,
    apply_pan_envelope,
    amp_osc_waveform,
    AMP_OSC_SHAPE_MAP,
)


def _parse_bool(value, default=False):
    """Convert various representations to bool.

    Accepts booleans, numeric values, and common string forms such as
    "true"/"false". Any unrecognised value returns ``default``.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes", "on"}:
            return True
        if v in {"false", "0", "no", "off"}:
            return False
    return default


@numba.njit(fastmath=True)
def _trapezoid_envelope_scalar(t_in_cycle, cycle_len, ramp_percent, gap_percent):
    """Scalar version of the trapezoidal envelope generator."""
    if cycle_len <= 0.0:
        return 0.0

    audible_len = (1.0 - gap_percent) * cycle_len
    if audible_len <= 0.0:
        return 0.0

    ramp_total = audible_len * ramp_percent * 2.0
    if ramp_total > audible_len:
        ramp_total = audible_len

    stable_len = audible_len - ramp_total
    ramp_up_len = ramp_total / 2.0
    stable_end = ramp_up_len + stable_len

    if t_in_cycle >= audible_len:
        return 0.0
    if t_in_cycle < ramp_up_len:
        return 0.0 if ramp_up_len == 0.0 else t_in_cycle / ramp_up_len
    if t_in_cycle < stable_end:
        return 1.0
    if ramp_up_len == 0.0:
        return 0.0
    return 1.0 - (t_in_cycle - stable_end) / ramp_up_len


@numba.njit(fastmath=True)
def _isochronic_tone_core(
    N, duration, sample_rate, initial_offset,
    ampL, ampR, baseFreq, beatFreq, force_mono,
    startPhaseL, startPhaseR,
    ampOscDepthL, ampOscFreqL,
    ampOscDepthR, ampOscFreqR,
    freqOscRangeL, freqOscFreqL,
    freqOscRangeR, freqOscFreqR,
    freqOscSkewL, freqOscSkewR,
    freqOscPhaseOffsetL, freqOscPhaseOffsetR,
    ampOscPhaseOffsetL, ampOscPhaseOffsetR,
    ampOscSkewL, ampOscSkewR,
    phaseOscFreq, phaseOscRange,
    rampPercent, gapPercent,
    ampOscShape, ampOscPulseDuty,
):
    if N <= 0:
        return np.zeros((0, 2), dtype=np.float32), startPhaseL, startPhaseR

    out = np.empty((N, 2), dtype=np.float32)
    dt = duration / N if N > 0 else 0.0

    phaseL = startPhaseL
    phaseR = startPhaseR

    cycle_len = 1.0 / beatFreq if beatFreq > 1e-9 else 0.0
    # cycle_phase is calculated per sample from absolute time

    for i in range(N):
        t = i * dt + initial_offset

        vibL = (freqOscRangeL * 0.5) * skewed_sine_phase(_frac(freqOscFreqL * t + freqOscPhaseOffsetL/(2*np.pi)), freqOscSkewL)
        vibR = (freqOscRangeR * 0.5) * skewed_sine_phase(_frac(freqOscFreqR * t + freqOscPhaseOffsetR/(2*np.pi)), freqOscSkewR)

        instL = baseFreq + vibL
        instR = baseFreq + vibR

        if force_mono:
            instL = baseFreq
            instR = baseFreq

        if instL < 0.0:
            instL = 0.0
        if instR < 0.0:
            instR = 0.0

        phaseL += 2 * np.pi * instL * dt
        phaseR += 2 * np.pi * instR * dt

        phL = phaseL
        phR = phaseR

        if phaseOscFreq != 0.0 or phaseOscRange != 0.0:
            dphi = (phaseOscRange * 0.5) * np.sin(2 * np.pi * phaseOscFreq * t)
            phL -= dphi
            phR += dphi

        if cycle_len > 0.0:
            cycle_phase = _frac(t * beatFreq)
            t_in_cycle = cycle_phase * cycle_len
        else:
            t_in_cycle = 0.0

        iso = _trapezoid_envelope_scalar(t_in_cycle, cycle_len, rampPercent, gapPercent)

        envL = 1.0 - ampOscDepthL * (
            0.5 * (1.0 + amp_osc_waveform(_frac(ampOscFreqL * t + ampOscPhaseOffsetL/(2*np.pi)), ampOscSkewL, ampOscShape, ampOscPulseDuty))
        )
        envR = 1.0 - ampOscDepthR * (
            0.5 * (1.0 + amp_osc_waveform(_frac(ampOscFreqR * t + ampOscPhaseOffsetR/(2*np.pi)), ampOscSkewR, ampOscShape, ampOscPulseDuty))
        )

        out[i, 0] = np.float32(np.sin(phL) * iso * envL * ampL)
        out[i, 1] = np.float32(np.sin(phR) * iso * envR * ampR)

    return out, phaseL, phaseR


def isochronic_tone(duration, sample_rate=44100, initial_offset=0.0, **params):
    """Generate an isochronic tone with extended modulation options."""

    pan_default = float(params.get('pan', 0.0))
    pan_range_min = np.clip(float(params.get('panRangeMin', pan_default)), -1.0, 1.0)
    pan_range_max = np.clip(float(params.get('panRangeMax', pan_default)), -1.0, 1.0)
    if pan_range_min > pan_range_max:
        pan_range_min, pan_range_max = pan_range_max, pan_range_min
    pan_type = str(params.get('panType', 'linear')).strip().lower()
    pan_freq = float(params.get('panFreq', 0.0))
    pan_phase = float(params.get('panPhase', 0.0))

    # Extended parameters matching ``binaural_beat`` (glitch parameters omitted)
    ampL = float(params.get('ampL', 0.5))
    ampR = float(params.get('ampR', 0.5))
    baseFreq = float(params.get('baseFreq', 200.0))
    beatFreq = float(params.get('beatFreq', 4.0))  # Pulse rate
    force_mono = bool(params.get('forceMono', False))
    startPhaseL = float(params.get('startPhaseL', 0.0))
    startPhaseR = float(params.get('startPhaseR', 0.0))
    ampOscDepthL = float(params.get('ampOscDepthL', 0.0))
    ampOscFreqL = float(params.get('ampOscFreqL', 0.0))
    ampOscDepthR = float(params.get('ampOscDepthR', 0.0))
    ampOscFreqR = float(params.get('ampOscFreqR', 0.0))
    freqOscRangeL = float(params.get('freqOscRangeL', 0.0))
    freqOscFreqL = float(params.get('freqOscFreqL', 0.0))
    freqOscRangeR = float(params.get('freqOscRangeR', 0.0))
    freqOscFreqR = float(params.get('freqOscFreqR', 0.0))
    freqOscSkewL = float(params.get('freqOscSkewL', 0.0))
    freqOscSkewR = float(params.get('freqOscSkewR', 0.0))
    freqOscPhaseOffsetL = float(params.get('freqOscPhaseOffsetL', 0.0))
    freqOscPhaseOffsetR = float(params.get('freqOscPhaseOffsetR', 0.0))
    ampOscPhaseOffsetL = float(params.get('ampOscPhaseOffsetL', 0.0))
    ampOscPhaseOffsetR = float(params.get('ampOscPhaseOffsetR', 0.0))
    ampOscSkewL = float(params.get('ampOscSkewL', 0.0))
    ampOscSkewR = float(params.get('ampOscSkewR', 0.0))
    ampOscShape_str = str(params.get('ampOscShape', 'sine')).lower()
    ampOscShape_int = AMP_OSC_SHAPE_MAP.get(ampOscShape_str, 0)
    ampOscPulseDuty = float(params.get('ampOscPulseDuty', 0.5))
    phaseOscFreq = float(params.get('phaseOscFreq', 0.0))
    phaseOscRange = float(params.get('phaseOscRange', 0.0))

    rampPercent = float(params.get('rampPercent', 0.2))
    gapPercent = float(params.get('gapPercent', 0.15))
    harmonic_suppression = _parse_bool(params.get('harmonicSuppression', False))

    N = int(sample_rate * duration)
    audio, finalL, finalR = _isochronic_tone_core(
        N,
        float(duration),
        float(sample_rate),
        float(initial_offset),
        ampL,
        ampR,
        baseFreq,
        beatFreq,
        force_mono,
        startPhaseL,
        startPhaseR,
        ampOscDepthL,
        ampOscFreqL,
        ampOscDepthR,
        ampOscFreqR,
        freqOscRangeL,
        freqOscFreqL,
        freqOscRangeR,
        freqOscFreqR,
        freqOscSkewL,
        freqOscSkewR,
        freqOscPhaseOffsetL,
        freqOscPhaseOffsetR,
        ampOscPhaseOffsetL,
        ampOscPhaseOffsetR,
        ampOscSkewL,
        ampOscSkewR,
        phaseOscFreq,
        phaseOscRange,
        rampPercent,
        gapPercent,
        ampOscShape_int,
        ampOscPulseDuty,
    )

    pan_min = min(pan_range_min, pan_range_max)
    pan_max = max(pan_range_min, pan_range_max)

    if audio.size and (
        not np.isclose(pan_min, 0.0)
        or not np.isclose(pan_max, 0.0)
        or not np.isclose(pan_freq, 0.0)
    ):
        pan_curve = generate_pan_envelope(
            audio.shape[0],
            sample_rate,
            0.0,
            pan_min,
            pan_max,
            pan_freq,
            pan_type=pan_type,
            initial_phase=pan_phase,
        )
        apply_pan_envelope(audio, pan_curve)

    if harmonic_suppression:
        nyq = 0.5 * sample_rate
        cutoff = min(baseFreq * 1.5, nyq - 1.0)
        b, a = butter(4, cutoff / nyq, btype='low')
        audio = filtfilt(b, a, audio, axis=0)

    state = {
        'startPhaseL': finalL,
        'startPhaseR': finalR
    }
    return audio.astype(np.float32), state


def isochronic_tone_transition(
    duration, sample_rate=44100, initial_offset=0.0, transition_duration=None, **params
):

    """Transitioning version of :func:`isochronic_tone`."""

    startAmpL = float(params.get('startAmpL', params.get('ampL', 0.5)))
    endAmpL = float(params.get('endAmpL', startAmpL))
    startAmpR = float(params.get('startAmpR', params.get('ampR', 0.5)))
    endAmpR = float(params.get('endAmpR', startAmpR))

    startBaseFreq = float(params.get('startBaseFreq', 200.0))
    endBaseFreq = float(params.get('endBaseFreq', startBaseFreq))
    startBeatFreq = float(params.get('startBeatFreq', 4.0))
    endBeatFreq = float(params.get('endBeatFreq', startBeatFreq))

    startForceMono = float(params.get('startForceMono', params.get('forceMono', 0.0)))
    endForceMono = float(params.get('endForceMono', startForceMono))
    startStartPhaseL = float(params.get('startStartPhaseL', params.get('startPhaseL', 0.0)))
    endStartPhaseL = float(params.get('endStartPhaseL', startStartPhaseL))
    startStartPhaseR = float(params.get('startStartPhaseR', params.get('startPhaseR', 0.0)))
    endStartPhaseR = float(params.get('endStartPhaseR', startStartPhaseR))

    startAODL = float(params.get('startAmpOscDepthL', params.get('ampOscDepthL', 0.0)))
    endAODL = float(params.get('endAmpOscDepthL', startAODL))
    startAOFL = float(params.get('startAmpOscFreqL', params.get('ampOscFreqL', 0.0)))
    endAOFL = float(params.get('endAmpOscFreqL', startAOFL))
    startAODR = float(params.get('startAmpOscDepthR', params.get('ampOscDepthR', 0.0)))
    endAODR = float(params.get('endAmpOscDepthR', startAODR))
    startAOFR = float(params.get('startAmpOscFreqR', params.get('ampOscFreqR', 0.0)))
    endAOFR = float(params.get('endAmpOscFreqR', startAOFR))
    startAmpOscSkewL = float(params.get('startAmpOscSkewL', params.get('ampOscSkewL', 0.0)))
    endAmpOscSkewL = float(params.get('endAmpOscSkewL', startAmpOscSkewL))
    startAmpOscSkewR = float(params.get('startAmpOscSkewR', params.get('ampOscSkewR', 0.0)))
    endAmpOscSkewR = float(params.get('endAmpOscSkewR', startAmpOscSkewR))
    startAmpOscPhaseOffsetL = float(params.get('startAmpOscPhaseOffsetL', params.get('ampOscPhaseOffsetL', 0.0)))
    endAmpOscPhaseOffsetL = float(params.get('endAmpOscPhaseOffsetL', startAmpOscPhaseOffsetL))
    startAmpOscPhaseOffsetR = float(params.get('startAmpOscPhaseOffsetR', params.get('ampOscPhaseOffsetR', 0.0)))
    endAmpOscPhaseOffsetR = float(params.get('endAmpOscPhaseOffsetR', startAmpOscPhaseOffsetR))

    startFORL = float(params.get('startFreqOscRangeL', params.get('freqOscRangeL', 0.0)))
    endFORL = float(params.get('endFreqOscRangeL', startFORL))
    startFOFL = float(params.get('startFreqOscFreqL', params.get('freqOscFreqL', 0.0)))
    endFOFL = float(params.get('endFreqOscFreqL', startFOFL))
    startFORR = float(params.get('startFreqOscRangeR', params.get('freqOscRangeR', 0.0)))
    endFORR = float(params.get('endFreqOscRangeR', startFORR))
    startFOFR = float(params.get('startFreqOscFreqR', params.get('freqOscFreqR', 0.0)))
    endFOFR = float(params.get('endFreqOscFreqR', startFOFR))
    startFreqOscSkewL = float(params.get('startFreqOscSkewL', params.get('freqOscSkewL', 0.0)))
    endFreqOscSkewL = float(params.get('endFreqOscSkewL', startFreqOscSkewL))
    startFreqOscSkewR = float(params.get('startFreqOscSkewR', params.get('freqOscSkewR', 0.0)))
    endFreqOscSkewR = float(params.get('endFreqOscSkewR', startFreqOscSkewR))
    startFreqOscPhaseOffsetL = float(params.get('startFreqOscPhaseOffsetL', params.get('freqOscPhaseOffsetL', 0.0)))
    endFreqOscPhaseOffsetL = float(params.get('endFreqOscPhaseOffsetL', startFreqOscPhaseOffsetL))
    startFreqOscPhaseOffsetR = float(params.get('startFreqOscPhaseOffsetR', params.get('freqOscPhaseOffsetR', 0.0)))
    endFreqOscPhaseOffsetR = float(params.get('endFreqOscPhaseOffsetR', startFreqOscPhaseOffsetR))

    startPOF = float(params.get('startPhaseOscFreq', params.get('phaseOscFreq', 0.0)))
    endPOF = float(params.get('endPhaseOscFreq', startPOF))
    startPOR = float(params.get('startPhaseOscRange', params.get('phaseOscRange', 0.0)))
    endPOR = float(params.get('endPhaseOscRange', startPOR))

    startRampPercent = float(params.get('startRampPercent', params.get('rampPercent', 0.2)))
    endRampPercent = float(params.get('endRampPercent', startRampPercent))
    startGapPercent = float(params.get('startGapPercent', params.get('gapPercent', 0.15)))
    endGapPercent = float(params.get('endGapPercent', startGapPercent))
    startHarmonicSuppression = _parse_bool(
        params.get('startHarmonicSuppression', params.get('harmonicSuppression', False))
    )
    endHarmonicSuppression = _parse_bool(params.get('endHarmonicSuppression', startHarmonicSuppression))
    harmonic_suppression = startHarmonicSuppression or endHarmonicSuppression
    start_pan_value = float(params.get('startPan', params.get('pan', 0.0)))
    end_pan_value = float(params.get('endPan', start_pan_value))
    startPanRangeMin = np.clip(
        float(params.get('startPanRangeMin', params.get('panRangeMin', start_pan_value))),
        -1.0,
        1.0,
    )
    endPanRangeMin = np.clip(
        float(params.get('endPanRangeMin', params.get('panRangeMin', end_pan_value))),
        -1.0,
        1.0,
    )
    startPanRangeMax = np.clip(
        float(params.get('startPanRangeMax', params.get('panRangeMax', start_pan_value))),
        -1.0,
        1.0,
    )
    endPanRangeMax = np.clip(
        float(params.get('endPanRangeMax', params.get('panRangeMax', end_pan_value))),
        -1.0,
        1.0,
    )
    if startPanRangeMin > startPanRangeMax:
        startPanRangeMin, startPanRangeMax = startPanRangeMax, startPanRangeMin
    if endPanRangeMin > endPanRangeMax:
        endPanRangeMin, endPanRangeMax = endPanRangeMax, endPanRangeMin
    startPanType = str(params.get('startPanType', params.get('panType', 'linear'))).strip().lower()
    endPanType = str(params.get('endPanType', startPanType)).strip().lower()
    if startPanType != endPanType:
        raise ValueError('Transition pan types must match for isochronic_tone voices.')
    startPanFreq = float(params.get('startPanFreq', params.get('panFreq', 0.0)))
    endPanFreq = float(params.get('endPanFreq', startPanFreq))
    startPanPhase = float(params.get('startPanPhase', params.get('panPhase', 0.0)))
    endPanPhase = float(params.get('endPanPhase', startPanPhase))

    ampOscShape_str = str(params.get('ampOscShape', 'sine')).lower()
    ampOscShape_int = AMP_OSC_SHAPE_MAP.get(ampOscShape_str, 0)
    startAmpOscPulseDuty = float(params.get('startAmpOscPulseDuty', params.get('ampOscPulseDuty', 0.5)))
    endAmpOscPulseDuty = float(params.get('endAmpOscPulseDuty', startAmpOscPulseDuty))

    N = int(sample_rate * duration)
    if N <= 0:
        return np.zeros((0, 2))

    t = np.linspace(0, duration, N, endpoint=False)

    curve = params.get('transition_curve', 'linear')
    alpha = calculate_transition_alpha(
        duration, sample_rate, initial_offset, transition_duration, curve
    )

    # --- Interpolate Parameters ---
    base_freq_array = startBaseFreq + (endBaseFreq - startBaseFreq) * alpha

    beat_freq_array = startBeatFreq + (endBeatFreq - startBeatFreq) * alpha  # Pulse rate
    ramp_percent_array = startRampPercent + (endRampPercent - startRampPercent) * alpha
    gap_percent_array = startGapPercent + (endGapPercent - startGapPercent) * alpha


    # Ensure frequencies are non-negative
    instantaneous_carrier_freq_array = np.maximum(0.0, base_freq_array)
    instantaneous_beat_freq_array = np.maximum(0.0, beat_freq_array)
    ramp_percent_array = np.clip(ramp_percent_array, 0.0, 1.0)
    gap_percent_array = np.clip(gap_percent_array, 0.0, 1.0)

    # --- Carrier Wave (Time-Varying Frequency with vibrato) ---
    dt = 1.0 / sample_rate if N > 1 else duration

    # Vibrato using time-varying LFO frequency requires integrating the
    # instantaneous frequency rather than multiplying by absolute time.
    freq_osc_freq_L = startFOFL + (endFOFL - startFOFL) * alpha
    freq_osc_freq_R = startFOFR + (endFOFR - startFOFR) * alpha
    phase_offset_L = startFreqOscPhaseOffsetL + (endFreqOscPhaseOffsetL - startFreqOscPhaseOffsetL) * alpha
    phase_offset_R = startFreqOscPhaseOffsetR + (endFreqOscPhaseOffsetR - startFreqOscPhaseOffsetR) * alpha
    phase_L_fo = np.cumsum(freq_osc_freq_L) * dt + phase_offset_L / (2 * np.pi)
    phase_R_fo = np.cumsum(freq_osc_freq_R) * dt + phase_offset_R / (2 * np.pi)

    phase_L_frac = _frac(phase_L_fo)
    phase_R_frac = _frac(phase_R_fo)
    skew_func = np.vectorize(skewed_sine_phase)
    vibL = (startFORL + (endFORL - startFORL) * alpha) / 2.0
    vibL *= skew_func(
        phase_L_frac,
        startFreqOscSkewL + (endFreqOscSkewL - startFreqOscSkewL) * alpha,
    )
    vibR = (startFORR + (endFORR - startFORR) * alpha) / 2.0
    vibR *= skew_func(
        phase_R_frac,
        startFreqOscSkewR + (endFreqOscSkewR - startFreqOscSkewR) * alpha,
    )

    inst_freq_L = instantaneous_carrier_freq_array + vibL
    inst_freq_R = instantaneous_carrier_freq_array + vibR

    force_mono_arr = startForceMono + (endForceMono - startForceMono) * alpha
    mono_mask = force_mono_arr > 0.5
    inst_freq_L[mono_mask] = instantaneous_carrier_freq_array[mono_mask]
    inst_freq_R[mono_mask] = instantaneous_carrier_freq_array[mono_mask]

    inst_freq_L = np.maximum(0.0, inst_freq_L)
    inst_freq_R = np.maximum(0.0, inst_freq_R)

    phase_inc_L = 2 * np.pi * inst_freq_L * dt
    phase_inc_R = 2 * np.pi * inst_freq_R * dt
    phase_L = (startStartPhaseL + (endStartPhaseL - startStartPhaseL) * alpha)
    phase_R = (startStartPhaseR + (endStartPhaseR - startStartPhaseR) * alpha)
    phase_L = phase_L + np.cumsum(np.concatenate(([0.0], phase_inc_L[:-1])))
    phase_R = phase_R + np.cumsum(np.concatenate(([0.0], phase_inc_R[:-1])))

    pOF_arr = startPOF + (endPOF - startPOF) * alpha
    pOR_arr = startPOR + (endPOR - startPOR) * alpha
    if np.any(pOF_arr != 0.0) or np.any(pOR_arr != 0.0):
        dphi = (pOR_arr / 2.0) * np.sin(2 * np.pi * pOF_arr * t)
        phase_L -= dphi
        phase_R += dphi

    carrier_L = np.sin(phase_L)
    carrier_R = np.sin(phase_R)

    # --- Isochronic Envelope (Time-Varying Pulse Rate) ---
    # Calculate time-varying cycle length
    cycle_len_array = np.zeros_like(instantaneous_beat_freq_array)
    valid_beat_mask = instantaneous_beat_freq_array > 1e-9

    with np.errstate(divide='ignore', invalid='ignore'):
        cycle_len_array[valid_beat_mask] = 1.0 / instantaneous_beat_freq_array[valid_beat_mask]

    # Calculate phase within the isochronic cycle (using time-varying pulse rate)
    beat_phase_cycles = np.cumsum(instantaneous_beat_freq_array * dt)

    # Calculate time within the current cycle (using time-varying cycle length)
    t_in_cycle = np.mod(beat_phase_cycles, 1.0) * cycle_len_array
    t_in_cycle[~valid_beat_mask] = 0.0

    # Generate the trapezoid envelope
    iso_env = trapezoid_envelope_vectorized(t_in_cycle, cycle_len_array, ramp_percent_array, gap_percent_array)


    _amp_osc_vec = np.vectorize(amp_osc_waveform)
    _duty_arr = startAmpOscPulseDuty + (endAmpOscPulseDuty - startAmpOscPulseDuty) * alpha
    env_amp_L = 1.0 - (startAODL + (endAODL - startAODL) * alpha) * (
        0.5 * (1.0 + _amp_osc_vec(
            _frac((startAOFL + (endAOFL - startAOFL) * alpha) * t +
                  (startAmpOscPhaseOffsetL + (endAmpOscPhaseOffsetL - startAmpOscPhaseOffsetL) * alpha) / (2*np.pi)),
            startAmpOscSkewL + (endAmpOscSkewL - startAmpOscSkewL) * alpha,
            ampOscShape_int,
            _duty_arr,
        ))
    )
    env_amp_R = 1.0 - (startAODR + (endAODR - startAODR) * alpha) * (
        0.5 * (1.0 + _amp_osc_vec(
            _frac((startAOFR + (endAOFR - startAOFR) * alpha) * t +
                  (startAmpOscPhaseOffsetR + (endAmpOscPhaseOffsetR - startAmpOscPhaseOffsetR) * alpha) / (2*np.pi)),
            startAmpOscSkewR + (endAmpOscSkewR - startAmpOscSkewR) * alpha,
            ampOscShape_int,
            _duty_arr,
        ))
    )

    ampL_arr = startAmpL + (endAmpL - startAmpL) * alpha
    ampR_arr = startAmpR + (endAmpR - startAmpR) * alpha

    left = carrier_L * iso_env * env_amp_L * ampL_arr
    right = carrier_R * iso_env * env_amp_R * ampR_arr

    audio = np.column_stack((left, right))

    if audio.size:
        pan_range_min_arr = startPanRangeMin + (endPanRangeMin - startPanRangeMin) * alpha
        pan_range_max_arr = startPanRangeMax + (endPanRangeMax - startPanRangeMax) * alpha
        pan_freq_arr = startPanFreq + (endPanFreq - startPanFreq) * alpha
        pan_phase_arr = startPanPhase + (endPanPhase - startPanPhase) * alpha

        if (
            np.any(~np.isclose(pan_range_min_arr, 0.0))
            or np.any(~np.isclose(pan_range_max_arr, 0.0))
            or np.any(~np.isclose(pan_freq_arr, 0.0))
        ):
            pan_curve = generate_pan_envelope(
                audio.shape[0],
                sample_rate,
                0.0,
                np.minimum(pan_range_min_arr, pan_range_max_arr),
                np.maximum(pan_range_min_arr, pan_range_max_arr),
                pan_freq_arr,
                pan_type=startPanType,
                initial_phase=pan_phase_arr,
            )
            apply_pan_envelope(audio, pan_curve)

    if harmonic_suppression:
        nyq = 0.5 * sample_rate
        mean_base_freq = float(np.mean(instantaneous_carrier_freq_array))
        cutoff = min(mean_base_freq * 1.5, nyq - 1.0)
        b, a = butter(4, cutoff / nyq, btype='low')
        audio = filtfilt(b, a, audio, axis=0)

    # Note: Volume envelope (like ADSR/Linen) is applied *within* generate_voice_audio if specified there.

    return audio.astype(np.float32)
