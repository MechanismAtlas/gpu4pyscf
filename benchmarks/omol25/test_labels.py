# Licensed under the Apache License, Version 2.0.
"""The offline checks run without a GPU runtime, PySCF, or dataset access."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import labels


class LabelAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.inputs = root / 'inputs.jsonl'
        self.target = root / 'labels.jsonl'
        self.h, self.b = labels.UNITS['ase2014']
        self.row = dict(id='H2', numbers=[1, 1], positions_A=[[0, 0, 0], [0, 0, .7]],
                        charge=0, multiplicity=1, energy_eV=-self.h,
                        forces_eV_A=[[.1, 0., 0.], [-.1, 0., 0.]])
        self.pred = dict(id='H2', geometry_sha256=labels.fingerprint(labels.geometry(self.row)),
                         method='default', converged=True, energy_Ha=-1.,
                         gradient_Ha_Bohr=[[-.1*self.b/self.h, 0., 0.], [.1*self.b/self.h, 0., 0.]])
        self.target.write_text(json.dumps(self.row) + '\n')

    @unittest.skipUnless(importlib.util.find_spec('pyscf'), 'requires PySCF')
    def test_atomic_basis_reuse(self):
        import numpy as np
        from pyscf import gto

        for z in ([1, 1], [35, 53], [37, 17], [74, 6, 1, 1], [1, 1]):
            coords = [[i, i * .1, 0.] for i in range(len(z))]
            number = sum(z)
            row = dict(numbers=z, charge=0, multiplicity=number % 2 + 1, positions_A=coords)
            with contextlib.redirect_stderr(io.StringIO()):
                full = gto.M(atom=list(zip(z, coords)), spin=number % 2, verbose=0,
                             basis='def2-tzvpd', ecp='def2-tzvpd')
            cached = labels.molecule(row)
            self.assertEqual(cached.nelec, full.nelec)
            self.assertEqual(cached._basis, full._basis)
            self.assertEqual(cached._ecp, full._ecp)
            for key in ('_atm', '_bas', '_ecpbas', '_env'):
                np.testing.assert_array_equal(getattr(cached, key), getattr(full, key))

    def test_singlet_identity(self):
        row = dict(self.row, unrestricted_singlet=True)
        self.target.write_text(json.dumps(row) + '\n')
        labels.prepare(self.target, self.inputs)
        g, = labels.records([self.inputs])
        self.assertTrue(g['unrestricted_singlet'])
        self.assertNotIn('energy_eV', g)
        with self.assertRaises(ValueError):
            labels.compare(row, self.pred, 'ase2014')
        pred = dict(self.pred, geometry_sha256=labels.fingerprint(g))
        self.assertTrue(labels.compare(row, pred, 'ase2014')['labels']['passed'])
        for invalid in (dict(row, multiplicity=3), dict(row, unrestricted_singlet=1),
                        dict(row, unrestricted_singlet='False')):
            with self.assertRaises(ValueError):
                labels.geometry(invalid)

    def test_sign_units_and_normalization(self):
        good = labels.compare(self.row, self.pred, 'ase2014')
        self.assertTrue(good['labels']['passed'])
        self.assertAlmostEqual(good['labels']['max_force_meV_A'], 0.)
        shifted = dict(self.pred, energy_Ha=-1. + .0002 / self.h)
        stats = labels.compare(self.row, shifted, 'ase2014')
        self.assertAlmostEqual(stats['labels']['signed_energy_meV_atom'], .1)
        self.assertTrue(stats['labels']['passed'])
        bad = dict(self.pred, gradient_Ha_Bohr=self.pred['gradient_Ha_Bohr'][::-1])
        stats = labels.compare(self.row, bad, 'ase2014')
        self.assertAlmostEqual(stats['labels']['max_force_meV_A'], 200.)
        self.assertFalse(stats['labels']['passed'])

    def test_force_balance(self):
        # Reversed forces can sum to zero but must still fail the component
        # gate. Use a nonzero label sum to catch a subtraction.
        bad = dict(self.pred, gradient_Ha_Bohr=self.pred['gradient_Ha_Bohr'][::-1])
        target = dict(self.row, forces_eV_A=[[.103, .004, 0.], [-.1, 0., 0.]])
        unit = .001 * self.b / self.h
        control = dict(self.pred, gradient_Ha_Bohr=[[0., 3*unit, 0.], [0., 0., -4*unit]])
        a = labels.compare(target, bad, 'ase2014', control)
        b = labels.compare(self.row, self.pred, 'ase2014', dict(control, converged=False))
        self.assertFalse(a['labels']['passed'])
        self.assertAlmostEqual(a['labels']['net_force_meV_A'], 0.)
        self.assertAlmostEqual(a['labels']['label_net_force_meV_A'], 5.)
        self.assertAlmostEqual(a['fp64_labels']['net_force_meV_A'], 5.)
        self.assertAlmostEqual(a['labels']['max_force_meV_A'], 203.)
        main = labels.summary([a, b], 'labels')
        ref = labels.summary([a, b], 'fp64_labels')
        self.assertAlmostEqual(main['median_label_net_force_meV_A'], 2.5)
        self.assertAlmostEqual(ref['median_label_net_force_meV_A'], 5.)
        self.assertAlmostEqual(ref['max_net_force_meV_A'], 5.)
        self.assertNotIn('max_net_force_meV_A', labels.summary([a, b], 'numerical'))

    def test_strict_thresholds(self):
        self.assertFalse(labels.errors(-.00015, 0., 1)['passed'])
        self.assertFalse(labels.errors(0., .005, 1)['passed'])

    def test_disjoint_intervals(self):
        def check(e, f, units='cert'):
            ref = dict(signed_energy_meV_atom=e, max_force_meV_A=f)
            return labels.disjoint_limits(ref, units)

        self.assertEqual(check(-.3, 10.), dict(energy=True, force=True))
        self.assertEqual(check(.299, 9.9), dict(energy=False, force=False))
        # The tiny difference between editions matters at the boundary.
        self.assertEqual(check(.3 - 5e-10, 10 - 2e-8), dict(energy=False, force=False))
        self.assertEqual(check(.3 - 5e-10, 10 - 2e-8, 'ase2014'),
                         dict(energy=True, force=True))

    def test_conflicts_use_only_converged_references(self):
        failed = dict(self.pred, converged=False)
        shifted = dict(self.row, energy_eV=self.row['energy_eV'] + .001)
        both = dict(shifted, forces_eV_A=[[0., 0., 0.]] * 2)
        rows = [labels.compare(y, failed, 'ase2014', r) for y, r in
                [(self.row, self.pred), (shifted, self.pred), (both, self.pred), (both, failed)]]
        summary = labels.summary(rows, 'fp64_labels')
        self.assertEqual(summary['compared'], 3)
        self.assertEqual(summary['disjoint_limits'], dict(energy=2, force=1, either=2))
        self.assertTrue(all(x['numerical'] is None for x in rows))

    def test_relative_energy_and_force_diagnostics(self):
        d = labels.Diagnostics()
        g = dict(numbers=[1, 3], charge=0, multiplicity=1)
        for offset in (2., -1., 0., 4.):
            item = dict(g, numbers=[3, 1]) if offset < 0 else g
            d.update(item, dict(signed_energy_meV_atom=offset), [[.001, -.002, 0.]] * 2)
        d.update(g, None)
        for other in (dict(numbers=[1, 1]), dict(charge=2), dict(multiplicity=3)):
            d.update(dict(g, **other), dict(signed_energy_meV_atom=100.), [[0., 0., 0.]] * 2)
        info = d.report()
        self.assertEqual((info['groups'], info['total_pairs'], info['compared_pairs']),
                         (1, 10, 6))
        self.assertAlmostEqual(info['relative_mae_meV_atom'], 17. / 6)
        self.assertEqual(info['relative_max_meV_atom'], 5.)
        self.assertEqual(info['force_components'], 42)
        self.assertAlmostEqual(info['force_mae_meV_A'], 4. / 7)
        self.assertEqual(info['force_p99_meV_A'], 2.)

    def test_relative_limit_counts_ties_and_equality(self):
        d = labels.Diagnostics()
        g = dict(numbers=[1, 1], charge=0, multiplicity=1)
        offsets = [0., 0., -.5, .5, -.5, 1./8., 0., 1.]
        for x in offsets:
            d.update(g, dict(signed_energy_meV_atom=x), [[0., 0., 0.]] * 2)
        d.update(g, None)
        report = d.report()
        expected = sum(abs(y - x) >= .5 for i, y in enumerate(offsets) for x in offsets[:i])
        self.assertEqual(report['pairs_outside_limit'], expected)
        self.assertEqual(report['compared_pairs'], 28)
        self.assertEqual(report['total_pairs'], 36)

    def test_fp64_audit_multiple_panels(self):
        second = self.target.with_name('second.jsonl')
        alt = dict(self.row, id='alt', energy_eV=-self.h + .002,
                   positions_A=[[0, 0, 0], [0, 0, .9]])
        triplet = dict(self.row, id='triplet', multiplicity=3)
        failed = dict(triplet, id='missing', positions_A=alt['positions_A'])
        second.write_text(''.join(json.dumps(r) + '\n' for r in (alt, triplet, failed)))
        entries = [dict(self.pred, id=r['id'], method='fp64', converged=r is not failed,
                        geometry_sha256=labels.fingerprint(labels.geometry(r)))
                   for r in (triplet, alt, failed, self.row)]
        args = SimpleNamespace(labels=[self.target, second], control=[self.inputs],
                               grid_response=False, units='ase2014')
        self.inputs.write_text(''.join(json.dumps(r) + '\n' for r in entries))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(labels.audit(args))
        data = json.loads(out.getvalue())
        total = data['all']
        self.assertEqual((total['total'], total['compared'], total['passed']), (4, 3, 2))
        self.assertEqual(total['diagnostics']['total_pairs'], 2)
        self.assertEqual(total['diagnostics']['pairs_outside_limit'], 1)
        self.assertEqual(total['diagnostics']['force_components'], 18)
        self.assertEqual(data['singlets']['diagnostics']['compared_pairs'], 1)
        self.assertEqual(data['non_singlets']['diagnostics']['compared_pairs'], 0)
        with self.assertRaises(ValueError):
            labels.audit(SimpleNamespace(**dict(vars(args), labels=[second])))
        with self.assertRaises(ValueError):
            labels.audit(SimpleNamespace(**dict(vars(args), grid_response=True)))

    def test_stale_or_invalid_input(self):
        for wrong in (dict(charge=1, multiplicity=2), dict(numbers=[1, 3]),
                      dict(positions_A=self.row['positions_A'][::-1]),
                      dict(multiplicity=2), dict(charge=True),
                      dict(forces_eV_A=[[0, 0, 0]]), dict(energy_eV=float('inf'))):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                labels.compare(dict(self.row, **wrong), self.pred, 'cert')
        for wrong in (dict(energy_Ha=float('nan')), dict(gradient_Ha_Bohr=[[0, 0, 0]]),
                      dict(converged='False')):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                labels.compare(self.row, dict(self.pred, **wrong), 'cert')

    def test_independent_gates(self):
        base = dict(self.pred, method='fp64')
        changed = dict(self.row, energy_eV=self.row['energy_eV'] + .01)
        row = labels.compare(changed, self.pred, 'ase2014', base)
        self.assertFalse(row['labels']['passed'])
        self.assertFalse(row['fp64_labels']['passed'])
        self.assertTrue(row['numerical']['passed'])
        base.update(converged=False)
        row = labels.compare(self.row, self.pred, 'ase2014', base)
        self.assertTrue(row['labels']['passed'])
        self.assertIsNone(row['numerical'])
        self.assertEqual(labels.summary([row], 'numerical'),
                         dict(total=1, compared=0, passed=0))

    def test_control_starts(self):
        g = labels.geometry(self.row)
        minao = dict(self.pred, method='fp64', fp64_start='minao')
        atom = dict(minao, fp64_start='atom', energy_Ha=-1.01,
                    gradient_Ha_Bohr=[[0., 0., 0.]] * 2)
        chosen = labels.compare_starts(g, minao, atom, False)
        self.assertEqual(chosen['fp64_start'], 'atom')
        self.assertEqual(chosen['gradient_Ha_Bohr'], atom['gradient_Ha_Bohr'])
        self.assertEqual(chosen['converged_starts'], ['minao', 'atom'])
        difference = chosen['start_difference']
        self.assertFalse(difference['passed'])
        self.assertAlmostEqual(difference['signed_energy_meV_atom'], -5 * labels.UNITS['cert'][0])
        self.assertAlmostEqual(difference['max_force_meV_A'], 100., places=4)
        other = dict(atom, converged=False)
        one = labels.compare_starts(g, minao, other, False)
        self.assertEqual(one['fp64_start'], 'minao')
        self.assertIsNone(one['start_difference'])
        neither = labels.compare_starts(g, dict(minao, converged=False), other, False)
        self.assertFalse(neither['converged'])
        self.assertEqual(neither['converged_starts'], [])
        self.assertIsNone(neither['fp64_start'])
        tie = labels.compare_starts(g, minao, dict(minao, fp64_start='atom'), False)
        self.assertTrue(tie['start_difference']['passed'])
        self.assertEqual(tie['fp64_start'], 'minao')
        for modified in (dict(atom, geometry_sha256='other'), dict(atom, id='wrong'),
                         dict(atom, method='default'), dict(atom, method='fp64-grid'),
                         dict(atom, fp64_start='minao'), dict(atom, energy_Ha=float('nan'))):
            with self.assertRaises(ValueError):
                labels.compare_starts(g, minao, modified, False)
        with self.assertRaises(ValueError):
            labels.compare_starts(self.row, minao, atom, False)
        with self.assertRaises(ValueError):
            labels.evaluate(g, False, fp64_start='atom')

    def test_control_files(self):
        labels.prepare(self.target, self.inputs)
        geometry = labels.geometry(self.row)
        paths = [self.inputs.with_name(start) for start in ('minao', 'atom')]
        for path in paths:
            result = True, 19, -1., self.pred['gradient_Ha_Bohr']
            with mock.patch.object(labels, 'evaluate', return_value=result) as call:
                row = labels.prediction(geometry, True, True, fp64_start=path.name)
                call.assert_called_once_with(geometry, True, True, fp64_start=path.name)
            self.assertEqual(row['fp64_start'], path.name)
            with path.open('x') as fp:
                labels.emit(fp, row)
        args = SimpleNamespace(inputs=self.inputs, output=self.inputs.with_name('chosen'),
                               minao=paths[:1], atom=paths[1:], grid_response=True)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertFalse(labels.controls(args))
        self.assertEqual(json.loads(buf.getvalue())['both_agree'], 1)
        selected, = labels.records([args.output])
        self.assertEqual(selected['method'], 'fp64-grid')
        with self.assertRaises(FileExistsError):
            labels.controls(args)
        args.output = self.inputs.with_name('incomplete')
        with self.inputs.open('a') as fp:
            labels.emit(fp, dict(geometry, id='new'))
        with self.assertRaises(ValueError):
            labels.controls(args)
        self.assertFalse(args.output.exists())

    def test_blind_and_join(self):
        with self.target.open('a') as fp:
            labels.emit(fp, dict(self.row, id='H2b'))
        labels.prepare(self.target, self.inputs)
        inputs = list(labels.records([self.inputs]))
        self.assertEqual(set(inputs[0]), {'id', 'positions_A', 'numbers', 'charge', 'multiplicity'})
        with self.assertRaises(FileExistsError):
            labels.prepare(self.target, self.inputs)
        parts = []
        for part in range(2):
            out = self.target.parent / f'tile{part}'
            args = SimpleNamespace(inputs=self.inputs, output=out, part=part, parts=2, fp64=False)
            values = (part == 0, 12, -1., self.pred['gradient_Ha_Bohr'])
            with mock.patch.object(labels, 'evaluate', return_value=values) as call:
                self.assertEqual(labels.predict(args), part)
                call.assert_called_once_with(inputs[part], False, False)
            parts.append(out)
        args = SimpleNamespace(labels=self.target, predictions=parts[::-1],
                               control=None, details=None, units='ase2014')
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertTrue(labels.score(args))
        stats = json.loads(buf.getvalue())['labels']
        self.assertEqual((stats['total'], stats['compared'], stats['passed']), (2, 1, 1))
        self.assertEqual(stats['diagnostics']['total_pairs'], 1)
        self.assertEqual(stats['diagnostics']['compared_pairs'], 0)
        self.assertNotIn('relative_mae_meV_atom', stats['diagnostics'])
        for files in (parts[:1], parts + parts, []):
            args.predictions = files
            with self.assertRaises(ValueError):
                labels.score(args)


if __name__ == '__main__':
    unittest.main()
