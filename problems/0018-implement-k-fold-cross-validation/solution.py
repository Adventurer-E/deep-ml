import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    """
    Generate train/test index splits for k-fold cross-validation.
    
    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds (default 5)
        shuffle: Whether to shuffle indices before splitting (default True)
    
    Returns:
        List of (train_indices, test_indices) tuples
    """
    # Your code here
    samples = list(range(0, n_samples))
    if shuffle:
        np.random.shuffle(samples)
    size_per_fold = [n_samples // k] * k
    for i in range(0, n_samples % k):
        size_per_fold[i] += 1
    folds = []
    index = 0
    for i in range(k):
        folds.append(samples[index : index + size_per_fold[i]])
        index += size_per_fold[i]
    result = []
    for i in range(k):
        test_indices = folds[i]
        train_indices = [x for l in (folds[0:i] + folds[i+1:]) for x in l]
        result.append((train_indices, test_indices))
    return result