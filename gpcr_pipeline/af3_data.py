"""Prepare and validate MSAs in the AF3 environment before inference."""

import json
import sys
from pathlib import Path


def fill_msas(input_path: Path, output_path: Path, require_templates: bool = True):
    """Fill MSAs; templates must be present when enabled and absent (an empty list) otherwise."""
    from alphafold3.common import folding_input
    from alphafold3.data import msa_server

    fold_input = folding_input.Input.from_json(input_path.read_text(), json_path=str(input_path))
    filled = msa_server.fill_missing_msas(fold_input)
    audit = []
    for chain in filled.chains:
        if isinstance(chain, folding_input.ProteinChain):
            depth = sum(line.startswith('>') for line in (chain.unpaired_msa or '').splitlines())
            if depth <= 1:
                raise RuntimeError(f'Chain {chain.id} has no MSA hits. The run stopped instead of using a single sequence.')
            if require_templates and not chain.templates:
                raise RuntimeError(f'Chain {chain.id} has no templates.')
            if not require_templates and chain.templates:
                raise RuntimeError(f'Chain {chain.id} has templates although templates are disabled.')
            audit.append({'chain': chain.id, 'unpaired_depth': depth,
                          'paired_depth': sum(line.startswith('>') for line in (chain.paired_msa or '').splitlines()),
                          'template_count': len(chain.templates or [])})
    output_path.write_text(filled.to_json(), encoding='utf-8')
    output_path.with_suffix('.msa_audit.json').write_text(json.dumps(audit, indent=2))


if __name__ == '__main__':
    fill_msas(Path(sys.argv[1]), Path(sys.argv[2]), require_templates='--no-templates' not in sys.argv[3:])
