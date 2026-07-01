import argparse
from pipeline import rank_candidates

parser = argparse.ArgumentParser()

parser.add_argument(
    "--candidates",
    required=True,
    help="Path to candidates.jsonl"
)

parser.add_argument(
    "--jd",
    default="data/job_description.docx",
    help="Path to JD document"
)

parser.add_argument(
    "--out",
    required=True,
    help="Output CSV path"
)

args = parser.parse_args()

if __name__ == "__main__":
    rank_candidates(
        candidates_path=args.candidates,
        jd_path=args.jd,
        output_path=args.out,
    )