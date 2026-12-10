"""Run frozen TRACE inference and write JSON and CSV results."""
from pathlib import Path
import argparse
import csv
import json

from .io import load_evidence
from .model import TraceModel, assemble_evidence
from .regional import TOLERANCES


def run(data_path=None, output_dir='outputs', *,
        estimation_tolerance=.02, spatial_tolerance=.02):
    data = load_evidence(data_path)
    model = TraceModel()
    whole_x = assemble_evidence(data['whole_spectral'], data['whole_material'], data['whole_spatial'])
    region_x = assemble_evidence(data['regional_spectral'], data['regional_material'], data['regional_spatial'])
    whole = model.whole(whole_x, data['whole_context_gate'])
    regional = model.regions(
        region_x, data['regional_context_gate'], data['region_weights'],
        estimation_tolerance=estimation_tolerance, spatial_tolerance=spatial_tolerance,
    )
    rows = []
    for i, name in enumerate(data['case_names'].tolist()):
        rows.append({
            'case': name,
            'trust': whole['trust'][i].tolist(),
            'estimation_risk': whole['estimation_risk'][i].tolist(),
            'spatial_loss_risk': whole['spatial_loss_risk'][i].tolist(),
            'expected_joint_failure_area': float(regional['joint_failure_area'][i]),
            'expected_joint_qualified_area': float(regional['joint_qualified_area'][i]),
            'pooled_product_joint_failure_area': float(regional['pooled_product_joint_failure_area'][i]),
        })
    result = {
        'tolerances': model.tolerances.tolist(),
        'regional_budgets': regional['regional_budgets'],
        'scope': 'One DC1 scene, five spatial arrangements, frozen inference only',
        'compatibility_corrected_inputs': whole['compatibility_corrected_inputs'],
        'cases': rows,
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (output / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'case', 'trust_at_0.02', 'estimation_risk_at_0.02', 'spatial_loss_risk_at_0.02',
            'expected_joint_failure_area', 'expected_joint_qualified_area',
            'pooled_product_joint_failure_area',
        ])
        for row in rows:
            writer.writerow([
                row['case'], row['trust'][1], row['estimation_risk'][1], row['spatial_loss_risk'][1],
                row['expected_joint_failure_area'], row['expected_joint_qualified_area'],
                row['pooled_product_joint_failure_area'],
            ])
    print('TRACE | whole-input tolerance 0.02 | all outputs in [0, 1]')
    print('Regional component limits:', *regional['regional_budgets'])
    print(f'{"Arrangement":20s} {"Trust":>8s} {"Est. risk":>10s} {"Spatial risk":>13s} {"Joint area":>11s} {"Pooled":>9s}')
    for row in rows:
        print(f"{row['case']:20s} {row['trust'][1]:8.4f} {row['estimation_risk'][1]:10.4f} "
              f"{row['spatial_loss_risk'][1]:13.4f} {row['expected_joint_failure_area']:11.4f} "
              f"{row['pooled_product_joint_failure_area']:9.4f}")
    print('Saved:', (output / 'results.json').resolve())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Custom NPZ evidence archive; defaults to the bundled example.')
    parser.add_argument('--output', type=Path, default=Path('outputs'), help='Results directory (default: ./outputs).')
    parser.add_argument('--estimation-tolerance', type=float, choices=TOLERANCES, default=.02)
    parser.add_argument('--spatial-tolerance', type=float, choices=TOLERANCES, default=.02)
    args = parser.parse_args(argv)
    try:
        run(args.data, args.output, estimation_tolerance=args.estimation_tolerance,
            spatial_tolerance=args.spatial_tolerance)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f'TRACE error: {exc}\n')


if __name__ == '__main__':
    main()
