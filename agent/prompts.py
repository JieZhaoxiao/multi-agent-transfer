"""The three main-experiment prompts with the paper's initial settings."""
from pathlib import Path
PROMPTS = {r: (Path(__file__).resolve().parent / (r + '.txt')).read_text(encoding='utf-8')
           for r in ('transfer', 'iteration', 'quality')}
def prompts_for_gamma_mode(gamma_mode):
    if gamma_mode != 'adaptive':
        raise ValueError('This release contains only the adaptive-gamma main method')
    return dict(PROMPTS)
