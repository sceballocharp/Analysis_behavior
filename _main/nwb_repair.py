"""Conservative NWB derivative export; original files are never modified."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import h5py
import numpy as np


def _values(dataset):
    if h5py.check_string_dtype(dataset.dtype):
        return dataset.asstr()[()]
    return dataset[()]


def repair_needs_trial_mapping(source):
    with h5py.File(source, 'r') as handle:
        trials = handle.get('intervals/trials')
        return trials is not None and not {'start_time', 'stop_time'}.issubset(trials)


def _check_preservation(source, destination):
    """Reject dropped/changed payload, including unknown legacy datasets."""
    with h5py.File(source, 'r') as original, h5py.File(destination, 'r') as rebuilt:
        paths = []
        original.visititems(lambda name, obj: paths.append(name)
                            if isinstance(obj, h5py.Dataset) else None)
        for path in paths:
            if path.startswith('specifications/') or path in ('identifier', 'file_create_date'):
                continue  # deliberately regenerated; original metadata in provenance
            if path not in rebuilt:
                raise ValueError(f'Export would lose {path}; no corrected file was saved.')
            a, b = original[path], rebuilt[path]
            if a.shape != b.shape:
                raise ValueError(f'Export changed shape of {path}.')
            # Compare large signals in chunks, and scalar/string data exactly.
            selections = [()] if not a.shape else [slice(i, i + 100000)
                                                      for i in range(0, len(a), 100000)]
            for selection in selections:
                x = a.asstr()[selection] if h5py.check_string_dtype(a.dtype) else a[selection]
                y = b.asstr()[selection] if h5py.check_string_dtype(b.dtype) else b[selection]
                if a.dtype.kind in 'fc':
                    same = np.array_equal(x, y, equal_nan=True)
                else:
                    same = np.array_equal(x, y)
                if not same:
                    raise ValueError(f'Export changed values in {path}.')
            for attr in ('unit', 'rate', 'conversion', 'offset', 'resolution'):
                if attr in a.attrs and (attr not in b.attrs or
                                        not np.array_equal(a.attrs[attr], b.attrs[attr])):
                    raise ValueError(f'Export changed {path} attribute {attr}.')


def repair_nwb(source, destination, *, allow_trial_mapping=False):
    """Rebuild recognized legacy tables, reserialize supported extensions, verify.

    Boundary inference is opt-in. Unsupported or lossy conversions fail before
    publishing a destination. Returns the provenance dictionary saved in scratch.
    """
    try:
        import pynwb
        from hdmf.common import DynamicTable
    except ImportError as exc:
        raise RuntimeError('PyNWB is missing. Run setup_python_env.bat first.') from exc
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('Choose a different filename; the original cannot be overwritten.')
    if destination.exists():
        raise ValueError('The destination already exists. Choose a new filename.')
    if not source.is_file():
        raise ValueError('Choose an existing NWB file.')
    trials = parameters = None
    with h5py.File(source, 'r') as handle:
        uses_sound = 'specifications/ndx-sound' in handle
        if uses_sound:
            try:
                import ndx_sound  # noqa: F401; register before constructing IO
            except ImportError as exc:
                raise RuntimeError('This file needs ndx-sound. Run setup_python_env.bat first.') from exc
        group = handle.get('intervals/trials')
        if group is not None and (not group.attrs.get('neurodata_type') or
                                 not {'start_time', 'stop_time'}.issubset(group)):
            trials = {key: _values(value) for key, value in group.items()}
        group = handle.get('acquisition/Parameters')
        if group is not None and not group.attrs.get('neurodata_type'):
            parameters = {key: _values(value) for key, value in group.items()}
        metadata = {key: str(_values(handle[key])) for key in ('identifier', 'file_create_date')
                    if key in handle}
    policy = 'preserved existing start_time/stop_time'
    if trials is not None:
        if 'id' not in trials:
            raise ValueError('Legacy trials lack IDs; automatic repair is not supported.')
        count = len(trials['id'])
        if any(np.ndim(v) != 1 or len(v) != count for v in trials.values()):
            raise ValueError('Legacy trial columns have incompatible shapes or lengths.')
        if len(np.unique(trials['id'])) != count:
            raise ValueError('Legacy trial IDs are not unique.')
        if not {'start_time', 'stop_time'}.issubset(trials):
            if not allow_trial_mapping or not {'trigger_time_s', 'trial_end_s'}.issubset(trials):
                raise ValueError('Cannot recover trial boundaries automatically. This layout '
                                 'needs confirmed trigger_time_s and trial_end_s columns.')
            trials['start_time'] = trials['trigger_time_s'].astype(float)
            trials['stop_time'] = trials['trial_end_s'].astype(float)
            policy = 'USER CONFIRMED: trigger_time_s -> start_time; trial_end_s -> stop_time'
        a, b = trials['start_time'], trials['stop_time']
        if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(b < a):
            raise ValueError('Invalid trial boundaries; automatic repair stopped.')
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    provenance = {'source': str(source), 'source_sha256': digest.hexdigest(),
                  'original_metadata': metadata, 'pynwb_version': pynwb.__version__,
                  'trial_boundary_policy': policy, 'repair_version': 1,
                  'scope': 'structural repair, not scientific-content certification'}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nwb_repair_', dir=destination.parent) as temp:
        scratch, output = Path(temp)/'source.nwb', Path(temp)/'corrected.nwb'
        shutil.copy2(source, scratch)
        with h5py.File(scratch, 'a') as handle:
            if trials is not None:
                del handle['intervals/trials']
            if parameters is not None:
                del handle['acquisition/Parameters']
        # Registered installed schemas bypass the known legacy ndx-sound cache.
        # Unknown extension layouts fail rather than losing their content.
        with pynwb.NWBHDF5IO(str(scratch), 'r', load_namespaces=not uses_sound) as reader:
            nwb = reader.read()
            nwb.fields['identifier'] = str(uuid4())
            if trials is not None:
                for name in trials:
                    if name not in ('id', 'start_time', 'stop_time'):
                        nwb.add_trial_column(name, description='Preserved legacy pyBEHAVIOR column: '+name)
                for i in range(len(trials['id'])):
                    nwb.add_trial(**{k: (int(v[i]) if k == 'id' else
                                          float(v[i]) if k in ('start_time', 'stop_time') else v[i])
                                     for k, v in trials.items()})
                if not len(trials['id']):
                    raise ValueError('Empty malformed trials table needs manual conversion.')
            if parameters is not None:
                if 'key' not in parameters or 'value' not in parameters:
                    raise ValueError('Unrecognized Parameters layout.')
                table = DynamicTable(name='Parameters', description='Preserved pyBEHAVIOR settings',
                                     id=parameters.get('id', np.arange(len(parameters['key']))))
                for name, data in parameters.items():
                    if name != 'id':
                        table.add_column(name=name, description='Original '+name, data=data)
                nwb.add_acquisition(table)
            nwb.add_scratch(json.dumps(provenance), name='pybehavior_repair_'+uuid4().hex,
                            description='Source identity and explicit structural repair policy')
            with pynwb.NWBHDF5IO(str(output), 'w') as writer:
                writer.export(src_io=reader, nwbfile=nwb, write_args={'link_data': False})
        errors = pynwb.validate(path=str(output))
        if errors:
            raise ValueError('Corrected file failed schema validation: '+str(errors))
        with pynwb.NWBHDF5IO(str(output), 'r', load_namespaces=True) as reader:
            nwb = reader.read()
            if nwb.trials is not None:
                nwb.trials.to_dataframe()
            if parameters is not None or 'acquisition/Parameters' in _source_paths(source):
                if 'Parameters' not in nwb.acquisition:
                    raise ValueError('Parameters would be lost after reopening.')
                nwb.acquisition['Parameters'].to_dataframe()
        _check_preservation(source, output)
        # Exclusive destination creation avoids overwriting even if another task
        # creates the requested filename while validation is running.
        created = False
        try:
            with destination.open('xb') as target, output.open('rb') as stream:
                created = True
                shutil.copyfileobj(stream, target)
        except Exception:
            if created:
                destination.unlink(missing_ok=True)
            raise
    return provenance


def _source_paths(source):
    with h5py.File(source, 'r') as handle:
        return {'acquisition/Parameters'} if 'acquisition/Parameters' in handle else set()


def show_repair_dialog(root, current_path=''):
    """Shared asynchronous action for Go/noGo, DMTS and Lever panels."""
    import queue
    import threading
    from tkinter import filedialog, messagebox, ttk
    current = Path(current_path) if current_path else None
    source = str(current) if current and current.is_file() else filedialog.askopenfilename(
        parent=root, title='Choose NWB to repair', filetypes=[('NWB files', '*.nwb')])
    if not source:
        return
    try:
        mapping = repair_needs_trial_mapping(source)
    except Exception as exc:
        messagebox.showerror('Cannot inspect NWB', str(exc), parent=root)
        return
    if mapping and not messagebox.askyesno('Confirm legacy trial boundaries',
            'This file lacks standard trial boundaries. Use trigger_time_s as start_time '
            'and trial_end_s as stop_time?\n\nOnly continue if these are the intended '
            'trial boundaries. This does not certify the timing or scientific content.', parent=root):
        return
    destination = filedialog.asksaveasfilename(parent=root, title='Save corrected NWB copy',
        initialdir=str(Path(source).parent), initialfile=Path(source).stem+'.corrected.nwb',
        defaultextension='.nwb', filetypes=[('NWB files', '*.nwb')])
    if not destination:
        return
    import tkinter as tk
    progress = tk.Toplevel(root)
    progress.title('Repair NWB')
    progress.transient(root)
    progress.grab_set()
    progress.protocol('WM_DELETE_WINDOW', lambda: None)
    ttk.Label(progress, text='Saving and verifying a corrected copy…', padding=20).pack()
    bar = ttk.Progressbar(progress, mode='indeterminate')
    bar.pack(fill='x', padx=20, pady=(0, 20))
    bar.start()
    result = queue.Queue()
    def worker():
        try:
            repair_nwb(source, destination, allow_trial_mapping=mapping)
            result.put((True, destination))
        except Exception as exc:
            result.put((False, str(exc)))
    def poll():
        try:
            success, detail = result.get_nowait()
        except queue.Empty:
            root.after(100, poll)
            return
        bar.stop()
        progress.grab_release()
        progress.destroy()
        if success:
            messagebox.showinfo('Corrected NWB saved',
                f'Saved and verified with PyNWB:\n{detail}\n\nThe original is unchanged. '
                'Use Browse NWB to select the corrected copy. Structural repair does not '
                'restore missing recordings or certify scientific content.', parent=root)
        else:
            messagebox.showerror('NWB repair failed', detail, parent=root)
    threading.Thread(target=worker, daemon=True).start()
    root.after(100, poll)
