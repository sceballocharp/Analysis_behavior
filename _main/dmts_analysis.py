"""Dual-lick DMTS analysis, with explicit timing and channel provenance."""
import numpy as np


def parameters(session):
    def decode(value):
        return value.decode('utf-8') if isinstance(value, bytes) else str(value)
    source = session.get('parameters', {})
    return {decode(k): decode(v) for k, v in source.items()} if isinstance(source, dict) else {}


def is_dmts_lick(session):
    p = parameters(session)
    return p.get('TaskType', p.get('task_type', '')).upper() == 'DMTS' and p.get('TriggerType', '').lower() == 'lick'


def signal_times(signal):
    if 'timestamps' in signal:
        return np.asarray(signal['timestamps'], dtype=float)
    return float(signal['start']) + np.arange(len(signal['data'])) / float(signal['rate'])


def crossings(signal, threshold):
    high = np.asarray(signal['data']) >= threshold
    return signal_times(signal)[np.flatnonzero(high & ~np.r_[False, high[:-1]])]


def score_trial(left, right, minimum, kind):
    if kind == 'blank':
        return 'Blank', ''
    lt = left[minimum - 1] if len(left) >= minimum else np.inf
    rt = right[minimum - 1] if len(right) >= minimum else np.inf
    if kind == 'nonmatch':
        return ('FalseAlarm', 'left') if np.isfinite(lt) else ('Correct', '')
    if not np.isfinite(min(lt, rt)):
        return 'Miss', ''
    return ('Hit', 'left') if lt <= rt else ('FalseAlarm', 'right')


def analyze_dmts(session):
    if 'dmts_analysis' in session:
        return session['dmts_analysis']
    p = parameters(session)
    def number(key, fallback=None):
        raw = p.get(key, p.get(fallback) if fallback else None)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f'DMTS requires a valid {key} parameter.') from None
        if not np.isfinite(value):
            raise ValueError(f'DMTS requires a finite {key} parameter.')
        return value
    duration = number('SoundDuration_s', 'sound_duration_s')
    delay = number('Delay_s', 'delay_s')
    response = number('ResponseWindow_s', 'response_window_s')
    minimum_value = number('Minlickcount', 'min_lick_count')
    if duration <= 0 or delay < 0 or response <= 0 or minimum_value < 1 or not minimum_value.is_integer():
        raise ValueError('Invalid DMTS timing or minimum lick count.')
    minimum = int(minimum_value)
    signals = session.get('signals', {})
    missing = [name for name in ('LeftLick', 'RightLick') if name not in signals]
    thresholds = {side: number('TAC' + side + 'Threshold', 'tac_' + side.lower() + '_threshold')
                  for side in ('Left', 'Right')}
    events = {side: crossings(signals[side + 'Lick'], thresholds[side])
              for side in ('Left', 'Right') if side + 'Lick' in signals}
    clocks = {side: signal_times(signals[side + 'Lick']) for side in events}
    steps = {}
    sorted_clocks = {}
    lick_values = {}
    for side, clock in clocks.items():
        intervals = np.diff(clock)
        steps[side] = float(np.median(intervals)) if len(intervals) else 0.
        sorted_clocks[side] = bool(np.all(intervals >= 0))
        lick_values[side] = np.asarray(signals[side + 'Lick']['data'])

    def window_values(times, values, start, end, ordered):
        if ordered:
            first, stop = np.searchsorted(times, (start, end))
            return values[first:stop]
        return values[(times >= start) & (times < end)]
    table = session['ResultsTable']
    if not {'SampleSoundId', 'TestSoundId'}.issubset(table.columns):
        raise ValueError('DMTS requires per-trial sample_sound_ids and test_sound_ids.')
    marker_signal = signals.get('TrialType')
    markers = (signal_times(marker_signal)[np.asarray(marker_signal['data']) == 99]
               if marker_signal is not None else np.flatnonzero(session['trialID']['full'] == 99) * 0.1)
    if 'StartTime' not in table and len(markers) != len(table):
        raise ValueError('DMTS trial markers do not match trial rows; cannot align lick counts safely.')
    which = signals.get('WhichSound')
    sound_onsets = []
    if which is not None:
        ids = np.asarray(which['data'])
        edges = np.flatnonzero((ids > 0) & (ids != np.r_[0, ids[:-1]]))
        sound_onsets = list(zip(signal_times(which)[edges], ids[edges]))
    trials = []
    for index, (_, row) in enumerate(table.iterrows()):
        sample, test = int(row.SampleSoundId), int(row.TestSoundId)
        kind = 'blank' if sample == 0 and test == 0 else 'match' if sample == test else 'nonmatch'
        start = float(row.StartTime) if 'StartTime' in table else float(markers[index])
        if not np.isfinite(start):
            raise ValueError(f'DMTS trial {index + 1} has no valid start time.')
        timing = 'trial start_time' if 'StartTime' in table else 'trial marker (0.1 s resolution)'
        candidates = [t for t, sid in sound_onsets if sid == sample and abs(t - start) <= 0.051
                      and row.get('StimulusSource', 'Sound') != 'LED']
        if candidates and kind != 'blank':
            start = min(candidates, key=lambda t: abs(t - start))
            timing = 'recorded sound onset + protocol durations'
        test_start = start + duration + delay
        rw_start, rw_end = test_start + duration, test_start + duration + response
        counts = {side: window_values(times, times, rw_start - 1e-9, rw_end - 1e-9, sorted_clocks[side])
                  for side, times in events.items()}
        def covers_window(side):
            times = clocks[side]
            if len(times) <= 1 or not (times[0] <= rw_start and times[-1] + steps[side] >= rw_end - 1e-9):
                return False
            selected = window_values(times, lick_values[side], rw_start, rw_end, sorted_clocks[side])
            return bool(len(selected) and np.all(np.isfinite(selected)))
        coverage = {side: side in clocks and covers_window(side) for side in ('Left', 'Right')}
        complete = all(coverage.values())
        outcome, choice = score_trial(counts.get('Left', []), counts.get('Right', []), minimum, kind) if complete else (None, '')
        saved = str(row.get('SavedOutcome', ''))
        if kind == 'blank':
            saved = 'Blank'
        trials.append(dict(index=index, sample_id=sample, test_id=test, kind=kind,
                           start=start, test_start=test_start, response_start=rw_start,
                           response_end=rw_end, timing=timing, events=counts,
                           outcome=outcome, saved_outcome=saved, choice=choice, response_coverage=coverage))
    # Missing channels/partial recordings retain recorded outcomes, explicitly labelled.
    effective = [t['outcome'] if t['outcome'] is not None else t['saved_outcome'] for t in trials]
    for name, values in {
        'DMTSKind': [t['kind'] for t in trials],
        'DMTSOutcome': effective,
        'DMTSOutcomeSource': ['signal' if t['outcome'] is not None else 'saved (incomplete signals)' for t in trials],
        'LeftLickCount': [len(t['events']['Left']) if 'Left' in t['events'] else np.nan for t in trials],
        'RightLickCount': [len(t['events']['Right']) if 'Right' in t['events'] else np.nan for t in trials],
        'DMTSChoice': [t['choice'] for t in trials],
        'ResponseStart': [t['response_start'] for t in trials],
        'ResponseEnd': [t['response_end'] for t in trials],
        'DMTSTiming': [t['timing'] for t in trials],
    }.items():
        table[name] = values
    def accuracy(kind):
        valid = [o for t, o in zip(trials, effective) if t['kind'] == kind and o in ('Hit', 'Miss', 'Correct', 'FalseAlarm')]
        return 100 * sum(o in ('Hit', 'Correct') for o in valid) / len(valid) if valid else float('nan')
    valid = [o for t, o in zip(trials, effective) if t['kind'] != 'blank' and o in ('Hit', 'Miss', 'Correct', 'FalseAlarm')]
    perf = dict(go=accuracy('match'), nogo=accuracy('nonmatch'),
                total=100 * sum(o in ('Hit', 'Correct') for o in valid) / len(valid) if valid else float('nan'),
                n_go=sum(t['kind'] == 'match' for t in trials),
                n_nogo=sum(t['kind'] == 'nonmatch' for t in trials),
                n_blank=sum(t['kind'] == 'blank' for t in trials), task='DMTS')
    by_sound = {}
    for sid in sorted({t['test_id'] for t in trials if t['kind'] != 'blank'}):
        values = [int(o in ('Hit', 'Correct')) for t, o in zip(trials, effective)
                  if t['test_id'] == sid and t['kind'] != 'blank' and o in ('Hit', 'Miss', 'Correct', 'FalseAlarm')]
        by_sound[sid] = dict(n_trials=len(values), n_FAs=sum(values),
                             FAs_pct=100 * sum(values) / len(values) if values else float('nan'),
                             allTrialsAsGO=values, metric='DMTS correct')
    result = dict(trials=trials, thresholds=thresholds, minimum=minimum, missing_channels=missing,
                  performance=perf, hit_by_sound=by_sound,
                  mismatch_count=sum(t['outcome'] is not None and t['outcome'] != t['saved_outcome'] for t in trials),
                  saved_fallback_count=sum(t['outcome'] is None for t in trials))
    session['dmts_analysis'] = result
    return result


def soundcopy_onset_latencies(session, threshold=.05):
    """First sample-onset crossing relative to unadjusted trial starts.

    Threshold is absolute deviation from the preceding 0.5 s median, in the
    stored SoundCopy units. Search ends before the protocol test onset.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('SoundCopy threshold must be positive and finite.')
    signal = session.get('signals', {}).get('SoundCopy')
    if signal is None:
        raise ValueError('SoundCopy channel not recorded.')
    times = signal_times(signal)
    values = np.asarray(signal['data'], dtype=float)
    if values.ndim != 1 or len(times) != len(values) or len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError('SoundCopy requires a one-dimensional trace with increasing sample times.')
    table = session['ResultsTable']
    if 'StartTime' in table:
        starts = np.asarray(table.StartTime, dtype=float)
        source = 'recorded trial start_time'
    else:
        marker = session.get('signals', {}).get('TrialType')
        starts = (signal_times(marker)[np.asarray(marker['data']) == 99] if marker is not None
                  else np.flatnonzero(np.asarray(session['trialID']['full']) == 99) * .1)
        source = 'trial marker' if marker is not None else 'trial marker (0.1 s resolution)'
    if len(starts) != len(table) or not np.all(np.isfinite(starts)) or np.any(np.diff(starts) <= 0):
        raise ValueError('Trial starts must be finite, increasing, and match the trial rows.')
    p = parameters(session)
    duration = float(p.get('SoundDuration_s', p.get('sound_duration_s')))
    delay = float(p.get('Delay_s', p.get('delay_s')))
    search_duration = duration + delay
    if not np.isfinite(search_duration) or search_duration <= 0:
        raise ValueError('Invalid sample-to-test duration.')
    results = []
    response_trials = analyze_dmts(session)['trials']
    sample_step = float(np.median(np.diff(times)))
    for index, ((_, row), start) in enumerate(zip(table.iterrows(), starts)):
        result = dict(trial=index + 1, start=start, onset=np.nan, latency_ms=np.nan, status='no onset',
                      sound1_end=np.nan, sound2_start=np.nan, onset_interval_ms=np.nan, gap_status='unavailable',
                      reward_window_start=np.nan, reward_window_ms=np.nan)
        results.append(result)
        if row.get('StimulusSource', 'Sound') in ('LED', 'Blank') or int(row.SampleSoundId) == 0:
            result['status'] = 'no sample sound'
            continue
        end = min(start + search_duration, starts[index + 1] if index + 1 < len(starts) else np.inf)
        lo, hi = np.searchsorted(times, [start, end])
        pre = values[np.searchsorted(times, start - .5):lo]
        if not len(pre) or not np.all(np.isfinite(pre)) or times[0] > start - .5:
            result['status'] = 'missing baseline'
            continue
        baseline = np.median(pre)
        if abs(pre[-1] - baseline) >= threshold:
            result['status'] = 'active at trial start'
            continue
        segment = values[lo:hi]
        if not len(segment) or not np.all(np.isfinite(segment)) or times[-1] + sample_step < end:
            result['status'] = 'incomplete recording'
            continue
        hits = np.flatnonzero(np.abs(segment - baseline) >= threshold)
        if len(hits):
            result['onset'] = float(times[lo + hits[0]])
            result['latency_ms'] = (result['onset'] - start) * 1000
            result['status'] = 'detected'
            window_start = response_trials[index].get('response_start', np.nan)
            if np.isfinite(window_start):
                result['reward_window_start'] = float(window_start)
                result['reward_window_ms'] = (window_start - result['onset']) * 1000
        if int(row.get('TestSoundId', 0)) == 0:
            result['gap_status'] = 'no test sound'
            continue
        # Split in the middle of the expected silent delay. Use measured
        # activity boundaries, never substitute the requested delay.
        split = start + duration + delay / 2
        gap_end = min(start + search_duration + duration,
                      starts[index + 1] if index + 1 < len(starts) else np.inf)
        mid, stop = np.searchsorted(times, [split, gap_end])
        if delay <= 0 or mid <= lo or stop <= mid or times[-1] + sample_step < gap_end:
            result['gap_status'] = 'no separable gap or incomplete recording'
            continue
        data = values[lo:stop]
        if not np.all(np.isfinite(data)):
            result['gap_status'] = 'incomplete recording'
            continue
        active = np.abs(data - baseline) >= threshold
        first = np.flatnonzero(active[:mid - lo])
        second = np.flatnonzero(active[mid - lo:])
        if not len(first) or not len(second):
            result['gap_status'] = 'missing sound 1 or sound 2'
            continue
        offset_index = lo + first[-1] + 1
        onset_index = mid + second[0]
        # Require silence around the split so continuous activity and waveform
        # zero crossings are not mistaken for an inter-sound interval.
        if (split - times[offset_index] < .005 or times[onset_index] - split < .005):
            result['gap_status'] = 'no clear silence around delay midpoint'
            continue
        result['sound1_end'] = float(times[offset_index])
        result['sound2_start'] = float(times[onset_index])
        result['onset_interval_ms'] = (result['sound2_start'] - result['onset']) * 1000
        result['gap_status'] = 'detected'
    return results, source


def plot_soundcopy_onset_latencies(session, threshold=.05, show=True):
    import matplotlib.pyplot as plt
    results, source = soundcopy_onset_latencies(session, threshold)
    fig, panels = plt.subplots(3, 2, figsize=(11, 11), gridspec_kw={'width_ratios': [2, 1]})
    ax, hist = panels[0]
    valid = [r for r in results if r['status'] == 'detected']
    latencies = [r['latency_ms'] for r in valid]
    ax.scatter([r['trial'] for r in valid], latencies, s=22, label='Detected onset')
    missing = [r for r in results if r['status'] != 'detected' and r['status'] != 'no sample sound']
    ax.scatter([r['trial'] for r in missing], [0] * len(missing), marker='x', color='red',
               transform=ax.get_xaxis_transform(), label='Unavailable (at plot edge)')
    ax.set(xlabel='Trial number (1-based)', ylabel='Trial start → SoundCopy onset (ms)')
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    if valid:
        hist.hist(latencies, bins=min(30, max(1, int(np.sqrt(len(valid))))), color='#2F6F9F')
        hist.set_title(f"n={len(valid)} · median {np.median(latencies):.2f} ms")
    else:
        hist.text(.5, .5, 'No detected sample onsets', transform=hist.transAxes, ha='center')
    hist.set(xlabel='Latency (ms)', ylabel='Trials')
    gap_ax, gap_hist = panels[1]
    gaps = [r for r in results if r['gap_status'] == 'detected']
    gap_values = [r['onset_interval_ms'] for r in gaps]
    gap_ax.scatter([r['trial'] for r in gaps], gap_values, s=22, color='#8B5AA5')
    unavailable = [r for r in results if r['gap_status'] != 'detected' and r['status'] != 'no sample sound']
    gap_ax.scatter([r['trial'] for r in unavailable], [0] * len(unavailable), marker='x', color='red',
                   transform=gap_ax.get_xaxis_transform(), label='Unavailable (at plot edge)')
    gap_ax.set(xlabel='Trial number (1-based)', ylabel='Sound 1 start → sound 2 start (ms)')
    gap_ax.grid(alpha=.2)
    gap_ax.legend(fontsize=8)
    if gaps:
        gap_hist.hist(gap_values, bins=min(30, max(1, int(np.sqrt(len(gaps))))), color='#8B5AA5')
        gap_hist.set_title(f'n={len(gaps)} · median {np.median(gap_values):.2f} ms')
    else:
        gap_hist.text(.5, .5, 'No detected onset intervals', transform=gap_hist.transAxes, ha='center')
    gap_hist.set(xlabel='Onset interval (ms)', ylabel='Trials')
    reward_ax, reward_hist = panels[2]
    reward_trials = [r for r in results if np.isfinite(r['reward_window_ms'])]
    reward_values = [r['reward_window_ms'] for r in reward_trials]
    reward_ax.scatter([r['trial'] for r in reward_trials], reward_values, s=22, color='#38864B')
    missing_reward = [r for r in results if not np.isfinite(r['reward_window_ms']) and r['status'] != 'no sample sound']
    reward_ax.scatter([r['trial'] for r in missing_reward], [0] * len(missing_reward), marker='x', color='red',
                      transform=reward_ax.get_xaxis_transform(), label='Unavailable (at plot edge)')
    reward_ax.set(xlabel='Trial number (1-based)', ylabel='Sound 1 start → reward window start (ms)')
    reward_ax.grid(alpha=.2)
    reward_ax.legend(fontsize=8)
    if reward_values:
        reward_hist.hist(reward_values, bins=min(30, max(1, int(np.sqrt(len(reward_values))))), color='#38864B')
        reward_hist.set_title(f'n={len(reward_values)} · median {np.median(reward_values):.2f} ms')
    else:
        reward_hist.text(.5, .5, 'No available window intervals', transform=reward_hist.transAxes, ha='center')
    reward_hist.set(xlabel='Window interval (ms)', ylabel='Trials')
    from collections import Counter
    counts = ', '.join(f'{key}: {value}' for key, value in Counter(r['status'] for r in results).items())
    fig.suptitle('DMTS recorded SoundCopy timing')
    fig.text(.5, .02, f'{source}; first |signal − pretrial median| ≥ {threshold:g} (stored units), before expected test onset.\n'
             f'{counts}\nSound onsets separated at protocol delay midpoint; ≥5 ms silence each side.\n'
             'Reward window = existing response-window start from task timing (not reward delivery).\n'
             'Threshold estimates of recorded signal boundaries; do not establish acoustic timing.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .17, 1, .93))
    if show:
        plt.show(block=False)
    return fig


def plot_dmts_trial(session, trial_index=0, show=True, block=False):
    import matplotlib.pyplot as plt
    analysis = analyze_dmts(session)
    trial = analysis['trials'][trial_index]
    start = trial['start']
    fig, axes = plt.subplots(4, 1, figsize=(8, 8.5), sharex=True)
    for ax, side, color in zip(axes[:2], ('Left', 'Right'), ('#2878B5', '#DB7130')):
        signal = session['signals'].get(side + 'Lick')
        if signal is None:
            ax.text(.5, .5, side + ' lick channel not recorded', transform=ax.transAxes, ha='center')
        else:
            times = signal_times(signal)
            mask = (times >= start - .5) & (times <= trial['response_end'] + 1)
            ax.plot(times[mask] - start, np.asarray(signal['data'])[mask], color=color, lw=.9)
            ax.axhline(analysis['thresholds'][side], color=color, ls='--', lw=.8)
            for event in trial['events'][side]:
                ax.axvline(event - start, color=color, alpha=.5, lw=.8)
        ax.set_ylabel(side + ' lick (V)')
    for ax, name in zip(axes[2:], ('WhichSound', 'SoundCopy')):
        signal = session['signals'].get(name)
        if signal is not None:
            times = signal_times(signal)
            mask = (times >= start - .5) & (times <= trial['response_end'] + 1)
            if name == 'WhichSound':
                ax.step(times[mask] - start, np.asarray(signal['data'])[mask],
                        where='post', color='#2F6F9F', lw=1.2)
            else:
                ax.plot(times[mask] - start, np.asarray(signal['data'])[mask], color='#555555', lw=.8)
        else:
            ax.text(.5, .5, name + ' channel not recorded', transform=ax.transAxes, ha='center')
        ax.set_ylabel('Sound ID\n(WhichSound)' if name == 'WhichSound' else 'SoundCopy')
        if name == 'WhichSound':
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    p = parameters(session)
    duration = float(p.get('SoundDuration_s', p.get('sound_duration_s')))
    for ax in axes:
        if trial['kind'] != 'blank':
            ax.axvspan(0, duration, color='#729BC5', alpha=.18, label='Sample')
            ax.axvspan(trial['test_start'] - start, trial['test_start'] - start + duration,
                       color='#B392C7', alpha=.2, label='Test')
        ax.axvspan(trial['response_start'] - start, trial['response_end'] - start,
                   color='#73B87A', alpha=.17, label='Response window')
        ax.set_xlim(-.5, trial['response_end'] - start + 1)
        ax.grid(alpha=.18)
    axes[0].legend(loc='upper right', fontsize=8)
    left = len(trial['events']['Left']) if 'Left' in trial['events'] else 'missing'
    right = len(trial['events']['Right']) if 'Right' in trial['events'] else 'missing'
    fig.suptitle(f"DMTS trial {trial_index + 1} · {trial['kind']} · sample {trial['sample_id']} → test {trial['test_id']}\n"
                 f"L/R counts: {left}/{right} · minimum {analysis['minimum']} · choice: {trial['choice'] or 'none'}\n"
                 f"Recalculated: {trial['outcome'] or 'unavailable'} · saved: {trial['saved_outcome'] or 'unavailable'}", fontsize=11)
    axes[-1].set_xlabel('Time from sample / blank onset (s)')
    fig.text(.5, .015, 'Timing: ' + trial['timing'], ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .035, 1, .9))
    if show:
        plt.show(block=block)
    return fig
