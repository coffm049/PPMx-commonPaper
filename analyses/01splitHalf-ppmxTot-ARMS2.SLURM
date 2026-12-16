#!/bin/bash
#SBATCH --job-name=splitHalfARMS2-v2.1
#SBATCH --output=logs/splitHalfARMS2-v2.1.out
#SBATCH --error=logs/splitHalfARMS2-v2.1.err
#SBATCH --time=96:00:00
#SBATCH --mem-per-cpu=32G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=coffm049@umn.edu

export PATH="$HOME/software/julia-1.11.7/bin:$PATH"

if [ "$(git -C ~/software/ProductPartitionModels.jl rev-parse --abbrev-ref HEAD)" != "v2.1" ]; then
  sleep $((RANDOM % 20))
  git -C ~/software/ProductPartitionModels.jl checkout v2.1
fi
cd ~/papers/ABCD-adhd/analyses_v3-dl-centered-repo/analyses

julia 01splitHalf-ppmxTot.jl 2
