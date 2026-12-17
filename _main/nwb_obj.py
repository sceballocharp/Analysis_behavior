# -*- coding: utf-8 -*-
"""
Created on Mon Apr 27 13:18:17 2026

@author: seceball
"""

from pathlib import Path
from datetime import datetime
import sys
import numpy as np
import pandas as pd
import h5py
from contextlib import nullcontext

class session_data_nwb():
    
    """
    nwb_path: Path
    Load behavior session data from an NWB file.

    This requires `h5py` to be installed in the current Python environment.
    The function tries a few common key names and keeps backward-compatible
    output keys used by the rest of this codebase.
    
    ['/acquisition/Lick/data',
     '/acquisition/Lick/starting_time',
     '/acquisition/Parameters/id',
     '/acquisition/Parameters/key',
     '/acquisition/Parameters/value',
     '/acquisition/Reward/data',
     '/acquisition/Reward/starting_time',
     '/acquisition/TTLstartcam1/data',
     '/acquisition/TTLstartcam1/starting_time',
     '/acquisition/TTLstartcam2/data',
     '/acquisition/TTLstartcam2/starting_time',
     '/acquisition/TTLtrigcamera1/data',
     '/acquisition/TTLtrigcamera1/starting_time',
     '/acquisition/TTLtrigcamera2/data',
     '/acquisition/TTLtrigcamera2/starting_time',
     '/acquisition/TTLtrigsounds/data',
     '/acquisition/TTLtrigsounds/starting_time',
     '/acquisition/TrialType/data',
     '/acquisition/TrialType/starting_time',
     '/file_create_date',
     '/general/source_script',
     '/general/subject/age',
     '/general/subject/sex',
     '/general/subject/species',
     '/general/subject/subject_id',
     '/identifier',
     '/intervals/trials/HMCF',
     '/intervals/trials/id',
     '/intervals/trials/response_time',
     '/intervals/trials/sound_ids',
     '/intervals/trials/start_time',
     '/intervals/trials/stop_time',
     '/intervals/trials/trial_type',
     '/session_description',
     '/session_start_time',
     '/specifications/core/2.9.0/namespace',
     '/specifications/core/2.9.0/nwb.base',
     '/specifications/core/2.9.0/nwb.behavior',
     '/specifications/core/2.9.0/nwb.device',
     '/specifications/core/2.9.0/nwb.ecephys',
     '/specifications/core/2.9.0/nwb.epoch',
     '/specifications/core/2.9.0/nwb.file',
     '/specifications/core/2.9.0/nwb.icephys',
     '/specifications/core/2.9.0/nwb.image',
     '/specifications/core/2.9.0/nwb.misc',
     '/specifications/core/2.9.0/nwb.ogen',
     '/specifications/core/2.9.0/nwb.ophys',
     '/specifications/core/2.9.0/nwb.retinotopy',
     '/specifications/hdmf-common/1.8.0/base',
     '/specifications/hdmf-common/1.8.0/namespace',
     '/specifications/hdmf-common/1.8.0/sparse',
     '/specifications/hdmf-common/1.8.0/table',
     '/specifications/hdmf-experimental/0.5.0/experimental',
     '/specifications/hdmf-experimental/0.5.0/namespace',
     '/specifications/hdmf-experimental/0.5.0/resources',
     '/specifications/ndx-sound/0.1.0/namespace',
     '/specifications/ndx-sound/0.1.0/ndx-sound.extensions',
     '/stimulus/presentation/SoundCopy/data',
     '/stimulus/presentation/SoundCopy/starting_time',
     '/stimulus/presentation/WhichSound/data',
     '/stimulus/presentation/WhichSound/starting_time',
     '/stimulus/templates/1/data',
     '/stimulus/templates/1/starting_time',
     '/stimulus/templates/10/data',
     '/stimulus/templates/10/starting_time',
     '/stimulus/templates/11/data',
     '/stimulus/templates/11/starting_time',
     '/stimulus/templates/12/data',
     '/stimulus/templates/12/starting_time',
     '/stimulus/templates/13/data',
     '/stimulus/templates/13/starting_time',
     '/stimulus/templates/14/data',
     '/stimulus/templates/14/starting_time',
     '/stimulus/templates/15/data',
     '/stimulus/templates/15/starting_time',
     '/stimulus/templates/16/data',
     '/stimulus/templates/16/starting_time',
     '/stimulus/templates/2/data',
     '/stimulus/templates/2/starting_time',
     '/stimulus/templates/3/data',
     '/stimulus/templates/3/starting_time',
     '/stimulus/templates/4/data',
     '/stimulus/templates/4/starting_time',
     '/stimulus/templates/5/data',
     '/stimulus/templates/5/starting_time',
     '/stimulus/templates/6/data',
     '/stimulus/templates/6/starting_time',
     '/stimulus/templates/7/data',
     '/stimulus/templates/7/starting_time',
     '/stimulus/templates/8/data',
     '/stimulus/templates/8/starting_time',
     '/stimulus/templates/9/data',
     '/stimulus/templates/9/starting_time',
     '/timestamps_reference_time']
    """
    
    def __init__(self,**kwargs):
        
        try:
            import h5py
        except Exception:
            raise ImportError("NWB loading requires h5py (or pynwb) in this Python environment.") 
        
        #print(kwargs)
        nwbfile = kwargs['nwbfile']
        self.nwb_path = Path(nwbfile)
        
        return
    
    ############################# 
    # INTERNAL

    def _all_dataset_paths(self,h5obj):
        paths = []
    
        def _visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                paths.append("/" + name)
    
        h5obj.visititems(_visitor)
        return paths
 
    #########################
    # MAIN
    
    def read_paths(self):
        with h5py.File(self.nwb_path, "r") as h5f:
            ds_paths = self._all_dataset_paths(h5f)
            self.ds_paths =  ds_paths
        return 
    
    def load(self):
        with h5py.File(self.nwb_path, "r") as handle:
            self.extract_continuous_signal(handle)
            self.get_parameters(handle)
            self.generate_results_table(handle, self.parameters)

    def extract_continuous_signal(self, handle=None):
        with (h5py.File(self.nwb_path, "r") if handle is None else nullcontext(handle)) as h5f:
            
            self.IR_signal = np.asarray(h5f['acquisition/IRFork/data'])
            self.signals = {}
            for name, group in [(name, h5f['acquisition'][name]) for name in
                                ('LeftLick', 'RightLick', 'Reward', 'TrialType')
                                if name in h5f['acquisition']] + [
                                    ('SoundCopy', h5f['stimulus/presentation/SoundCopy']),
                                    ('WhichSound', h5f['stimulus/presentation/WhichSound'])]:
                dataset = group['data']
                signal = {'data': np.asarray(dataset), 'conversion': dataset.attrs.get('conversion', 1.0),
                          'offset': dataset.attrs.get('offset', 0.0)}
                if 'timestamps' in group:
                    signal['timestamps'] = np.asarray(group['timestamps'])
                else:
                    signal['start'] = float(group['starting_time'][()])
                    signal['rate'] = float(group['starting_time'].attrs['rate'])
                self.signals[name] = signal
            self.sound_signal = self.signals['SoundCopy']['data']
            self.whichSound = self.signals['WhichSound']['data']
            self.reward_signal = self.signals['Reward']['data']
            self.trialtype = self.signals['TrialType']['data']
            
        return
    
    @staticmethod
    def _read_parameters(handle):
        group = handle['acquisition/Parameters']
        return dict(zip(np.asarray(group['key']), np.asarray(group['value'])))

    def generate_results_table(self, handle=None, parameters=None):
        
        with (h5py.File(self.nwb_path, "r") if handle is None else nullcontext(handle)) as h5f:

            result_by_trial_string = np.array(
                [
                    val.decode("utf-8") if isinstance(val, bytes) else val
                    for val in h5f['intervals']['trials']['HMCF'][:]
                ]
            )
            trial_type = np.array(
                [
                    val.decode("utf-8") if isinstance(val, bytes) else val
                    for val in h5f['intervals']['trials']['trial_type'][:]
                ]
            )
            
            ntrials = len(trial_type)
            ttypearr = np.zeros(ntrials)
            trial_type_as_string = np.char.strip(trial_type.astype(str))
            ttypeGO = np.isin(trial_type_as_string, ["Go", "go", "1"])
            ttypeNoGO = np.isin(trial_type_as_string, ["NoGo", "nogo", "NoGO", "2"])
            ttypearr[ttypeGO] = 1
            ttypearr[ttypeNoGO] = 2
            
            HIT = np.array(result_by_trial_string == 'Hit').astype(int)
            MISS = np.array(result_by_trial_string == 'Miss').astype(int)
            CR = np.array(result_by_trial_string == 'Correct').astype(int)
            FA = np.array(result_by_trial_string == 'FalseAlarm').astype(int)

            trials_group = h5f['intervals']['trials']
            data = {
                "TrialsId": np.array(h5f['intervals']['trials']['id'][:]),
                "SoundId": np.array(h5f['intervals']['trials']['sound_ids'][:]),
                "TrialType": np.array(ttypearr).astype(int),
                "Hit":      HIT,
                "Miss":     MISS,
                "CR":       CR,
                "FA":       FA,
            }
            if "start_time" in trials_group and "stop_time" in trials_group:
                data["StartTime"] = np.array(trials_group['start_time'][:])
                data["StopTime"] = np.array(trials_group['stop_time'][:])
            if "trigger_time_s" in trials_group:
                data["TriggerTime"] = np.asarray(trials_group["trigger_time_s"])
            for source, target in [('sample_sound_ids', 'SampleSoundId'),
                                   ('test_sound_ids', 'TestSoundId')]:
                if source in trials_group:
                    data[target] = np.asarray(trials_group[source])
            params = self._read_parameters(h5f) if parameters is None else parameters
            source = params.get(b'DMTSStimulusSource', params.get('DMTSStimulusSource', ''))
            stimulus_source = (source.decode('utf-8') if isinstance(source, bytes) else str(source)).strip().upper()
            if stimulus_source in ('LED', 'LIGHT', 'MIXED'):
                required = ('sample_light_id', 'test_light_id')
                if any(name not in trials_group for name in required):
                    raise ValueError('LED DMTS requires sample_light_id and test_light_id.')
                data['SampleLightId'] = np.asarray(trials_group['sample_light_id'])
                data['TestLightId'] = np.asarray(trials_group['test_light_id'])
                # Existing DMTS consumers use these compatibility column names.
                light_rows = ((data['SampleLightId'] != 0) | (data['TestLightId'] != 0))
                if stimulus_source in ('LED', 'LIGHT'):
                    light_rows = np.ones(ntrials, dtype=bool)
                data['RecordedSampleSoundId'] = data.get('SampleSoundId', np.zeros(ntrials, dtype=int)).copy()
                data['RecordedTestSoundId'] = data.get('TestSoundId', np.zeros(ntrials, dtype=int)).copy()
                if stimulus_source == 'MIXED' and np.any(light_rows & (
                        (data['RecordedSampleSoundId'] != 0) | (data['RecordedTestSoundId'] != 0))):
                    raise ValueError('Mixed DMTS trial has both sound and light IDs; cannot select its modality safely.')
                data['SampleSoundId'] = np.where(light_rows, data['SampleLightId'], data['RecordedSampleSoundId'])
                data['TestSoundId'] = np.where(light_rows, data['TestLightId'], data['RecordedTestSoundId'])
                data['SoundId'] = data['SampleSoundId'].copy()
                data['StimulusSource'] = np.where(light_rows, 'LED', np.where(
                    (data['SampleSoundId'] != 0) | (data['TestSoundId'] != 0), 'Sound', 'Blank'))
            for name in trials_group:
                if name.startswith('dmts_light_'):
                    values = np.asarray(trials_group[name])
                    if values.dtype.kind in ('S', 'O'):
                        values = np.array([v.decode('utf-8') if isinstance(v, bytes) else v
                                           for v in values])
                    data[name] = values
            data['SavedOutcome'] = result_by_trial_string
            
            self.results_table = pd.DataFrame(data)
        
        return 
    
    def get_parameters(self, handle=None):
        with (h5py.File(self.nwb_path, "r") if handle is None else nullcontext(handle)) as h5f:
            start_value = h5f['session_start_time'][()] if 'session_start_time' in h5f else None
            self.session_start_time = (start_value.decode('utf-8') if isinstance(start_value, bytes)
                                       else str(start_value) if start_value is not None else None)

            date_raw = h5f['file_create_date'][:]
            date_string_full = date_raw[0].decode('utf-8')
            dtf = datetime.fromisoformat(date_string_full)
            onlydatestring = dtf.date().isoformat()

            self.parameters = {'date': onlydatestring, **self._read_parameters(h5f)}
        return
