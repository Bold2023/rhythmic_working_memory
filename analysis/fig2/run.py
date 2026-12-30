"""Recompute Figure 2 A-E from C6 weights and fixed input schedules."""
import argparse
import behavior
import dynamics
import torch


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device for the sample-offset entry in D/E. A-C use CPU.')
    args = parser.parse_args()
    behavior.main()
    dynamics.main(args.device)
