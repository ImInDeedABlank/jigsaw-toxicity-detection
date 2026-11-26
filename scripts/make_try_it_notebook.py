"""Generate (and optionally execute) the ``notebooks/try_it.ipynb`` demo.

The notebook is a deliverable in its own right, so it is built from a script
instead of being hand-edited: regenerating it after a retrain is one command and
the cell sources stay reviewable in git.

    python scripts/make_try_it_notebook.py            # build, do not execute
    python scripts/make_try_it_notebook.py --execute  # build + run all cells

The executed notebook stores the real outputs of the saved final checkpoints.
If a checkpoint is absent the notebook says so instead of failing, so it can be
generated before the GPU runs finish.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "try_it.ipynb"


CELLS = [
    new_markdown_cell(
        "# Try it: label a new comment without retraining\n"
        "\n"
        "This notebook loads the two **saved final models** and labels new comments. "
        "Nothing is trained here: the weights, the tokeniser/vocabulary, the maximum "
        "length and the per-label decision thresholds all come from the `.pt` files in "
        "`checkpoints/`.\n"
        "\n"
        "The task is multi-label: one comment can carry several toxicity labels at once "
        "(`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`). "
        "A comment with no label above its threshold is reported as **clean**.\n"
        "\n"
        "> The thresholds were tuned on the development split, never on test. "
        "They are deliberately conservative for the rare labels (threat, identity hate) "
        "because those labels are under 1% of the data."
    ),
    new_code_cell(
        "import warnings\n"
        "warnings.filterwarnings('ignore')  # keep the demo output clean\n"
        "\n"
        "from pathlib import Path\n"
        "\n"
        "import pandas as pd\n"
        "import transformers\n"
        "\n"
        "# Keep the demo output readable: no HF load report and no download bars.\n"
        "transformers.logging.set_verbosity_error()\n"
        "try:\n"
        "    transformers.utils.logging.disable_progress_bar()\n"
        "except Exception:\n"
        "    pass\n"
        "\n"
        "from src.inference import format_prediction, label_comments, load_bundle\n"
        "\n"
        "# Find the repository root whether the notebook is run from the repo root or\n"
        "# from notebooks/ (Jupyter's working directory is where the kernel started).\n"
        "ROOT = Path.cwd().resolve()\n"
        "while not (ROOT / 'src').is_dir() and ROOT.parent != ROOT:\n"
        "    ROOT = ROOT.parent\n"
        "print('repository root:', ROOT)\n"
        "\n"
        "CHECKPOINTS = {\n"
        "    'final_bert': ROOT / 'checkpoints' / 'final_bert.pt',\n"
        "    'final_bilstm': ROOT / 'checkpoints' / 'final_bilstm.pt',\n"
        "}\n"
        "\n"
        "bundles = {}\n"
        "for name, path in CHECKPOINTS.items():\n"
        "    if path.is_file():\n"
        "        bundles[name] = load_bundle(path)\n"
        "        info = bundles[name]['meta']\n"
        "        print(f\"loaded {name}: kind={bundles[name]['kind']}, \"\n"
        "              f\"max_len={bundles[name]['max_len']}, \"\n"
        "              f\"thresholds={bundles[name]['thresholds']}\")\n"
        "    else:\n"
        "        print(f'missing {path} -- run the final GPU evaluation first')\n"
        "\n"
        "assert bundles, 'no final checkpoint found in checkpoints/'\n"
    ),
    new_markdown_cell(
        "## Label a handful of new comments\n"
        "\n"
        "The examples below are written for this demo only; they are **not** training "
        "data. Edit the list and re-run the cells to try your own comments."
    ),
    new_code_cell(
        "comments = [\n"
        "    'Thanks for fixing the citation on this page',              # clean\n"
        "    'This edit is stupid and so are you',                        # toxic + insult\n"
        "    'I will find you and hurt you',                              # threat\n"
        "    'Muslims are all terrorists and should be banned',           # toxic; identity hate just below its threshold\n"
        "    'Shut up, you worthless idiot',                              # insult\n"
        "    'The table on page 12 needs a source, please add one',       # clean\n"
        "]\n"
        "\n"
        "rows = []\n"
        "for name, bundle in bundles.items():\n"
        "    for result in label_comments(bundle, comments):\n"
        "        row = {'model': name, 'comment': result['text']}\n"
        "        row.update({label: round(prob, 3) for label, prob in result['probabilities'].items()})\n"
        "        row['flagged'] = ' + '.join(result['labels']) if result['labels'] else 'clean'\n"
        "        rows.append(row)\n"
        "\n"
        "pd.set_option('display.max_colwidth', 60)\n"
        "pd.DataFrame(rows)\n"
    ),
    new_markdown_cell(
        "## Human-readable verdicts\n"
        "\n"
        "`format_prediction` shows the decision and the three highest probabilities, "
        "so a moderator can see *why* a comment was flagged."
    ),
    new_code_cell(
        "for name, bundle in bundles.items():\n"
        "    print(f'== {name} ==')\n"
        "    for result in label_comments(bundle, comments):\n"
        "        print(f\"  {result['text'][:70]!r:74} -> {format_prediction(result)}\")\n"
        "    print()\n"
    ),
    new_markdown_cell(
        "## One comment in detail\n"
        "\n"
        "Per-label probabilities for a single comment, at the dev-tuned thresholds and "
        "at a fixed 0.5 threshold. The fixed-threshold column is shown only to make the "
        "effect of threshold tuning visible; the reported test numbers use the dev-tuned "
        "thresholds."
    ),
    new_code_cell(
        "comment = 'I will find you and hurt you'\n"
        "\n"
        "for name, bundle in bundles.items():\n"
        "    tuned = label_comments(bundle, [comment])[0]\n"
        "    at_05 = label_comments(bundle, [comment], threshold=0.5)[0]\n"
        "    detail = pd.DataFrame({\n"
        "        'label': list(tuned['probabilities']),\n"
        "        'probability': [round(p, 3) for p in tuned['probabilities'].values()],\n"
        "        'dev-tuned threshold': [bundle['thresholds'][label] for label in tuned['probabilities']],\n"
        "        'flagged (tuned)': [label in tuned['labels'] for label in tuned['probabilities']],\n"
        "        'flagged @0.5': [label in at_05['labels'] for label in tuned['probabilities']],\n"
        "    })\n"
        "    print(f'== {name} ==')\n"
        "    display(detail)\n"
    ),
    new_markdown_cell(
        "## Add your own comment\n"
        "\n"
        "Change `my_comment` below and run the cell. Text is cleaned the same way as the "
        "training data (URLs become `__url__`, IP addresses `__ip__`, whitespace collapsed) "
        "before tokenisation, so the demo behaves like the real pipeline."
    ),
    new_code_cell(
        "my_comment = 'You are an idiot and I will report you'\n"
        "\n"
        "for name, bundle in bundles.items():\n"
        "    result = label_comments(bundle, [my_comment])[0]\n"
        "    print(f'{name:12s} -> {format_prediction(result)}')\n"
    ),
    new_markdown_cell(
        "## What this notebook demonstrates\n"
        "\n"
        "* the full **train -> dev-tuned thresholds -> frozen model** artefact chain: "
        "inference needs no training data and no retraining;\n"
        "* the **why-flagged** requirement from the project proposal: probabilities and "
        "per-label decisions are reported separately, so a comment can be "
        "`toxic + threat` without an insult label;\n"
        "* why **thresholds matter** for rare labels: the same model predicts very "
        "different operating points at 0.5 and at the dev-tuned thresholds.\n"
        "\n"
        "Command-line equivalent:\n"
        "\n"
        "```powershell\n"
        "python -m src.inference --checkpoint checkpoints/final_bert.pt \\\n"
        "    --text \"This edit is stupid and so are you\"\n"
        "```"
    ),
]


def build() -> Path:
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    notebook = new_notebook(
        cells=CELLS,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
    )
    nbformat.write(notebook, NOTEBOOK)
    return NOTEBOOK


def execute() -> None:
    from nbclient import NotebookClient

    # ``python3`` may point at a different interpreter than the one with the
    # project requirements installed; prefer a kernelspec registered for this
    # project and fall back to the generic name on a fresh machine.
    kernel_name = "toxicity-dl"
    try:
        from jupyter_client.kernelspec import KernelSpecManager

        if kernel_name not in KernelSpecManager().find_kernel_specs():
            kernel_name = "python3"
    except Exception:
        kernel_name = "python3"

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=1800,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    client.execute()
    nbformat.write(notebook, NOTEBOOK)
    print(f"executed and saved {NOTEBOOK}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="run every cell and store outputs in the notebook")
    args = parser.parse_args()
    path = build()
    print(f"wrote {path} ({path.stat().st_size:,} bytes)")
    if args.execute:
        execute()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
