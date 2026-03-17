# csf3_demo

A minimal PyTorch MNIST demo project for testing a simple CSF3 workflow.

## Files
- `train_mnist.py`: trains a small MLP on MNIST and saves outputs
- `job_mnist_demo`: example Slurm job file for CSF3
- `environment.yml`: conda environment file
- `README.md`: this file

## What the script does
- downloads MNIST automatically
- trains a small MLP on the training set
- evaluates on the test set
- prints progress messages to standard output
- saves `results.csv` and `model.pt` in the project root

## Create the environment
```bash
conda env create -f environment.yml
```

## Submit job script
'cd' to your project file and then
```bash
sbatch job_mnist_demo
```
