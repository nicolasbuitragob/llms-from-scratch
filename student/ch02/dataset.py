"""Chapter 2 GPT-style dataset exercises.

Implement this file after the tokenizer basics work.

Suggested public API:
- create_input_target_pairs(token_ids, context_length, stride)
- GPTDatasetV1

Each dataset item should return:

```text
input_ids:  tensor shaped (context_length,)
target_ids: tensor shaped (context_length,)
```

The target should be the input shifted one token forward.
"""

import torch
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
    """Placeholder for your Chapter 2 dataset implementation."""

    def __init__(self, token_ids: list[int], context_length: int, stride: int = 1):
        self.token_ids: list[int] = token_ids
        self.context_length: int = context_length
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        input_ids:list[torch.Tensor] = []
        target_ids:list[torch.Tensor] = []

        for start_index in range(0, len(token_ids) - context_length, stride):
            input_window = torch.tensor(token_ids[start_index:start_index + context_length])
            target_window = torch.tensor(token_ids[start_index + 1:start_index + context_length + 1])
            input_ids.append(input_window)
            target_ids.append(target_window)
        self.input_ids = input_ids
        self.target_ids = target_ids
    
    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[index], self.target_ids[index]

        


  
def create_dataloader_v1(token_ids:list[int],
                         batch_size:int, 
                         context_length:int,
                         stride:int = 1,
                         shuffle:bool = False, 
                         drop_last:bool = True)-> torch.utils.data.DataLoader:

    dataset = GPTDatasetV1(token_ids, context_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)

if __name__ == "__main__":
    # Example usage
    token_ids = [1,2,3,4,5,6,7,8,9,10]
    context_length = 5
    dataset = GPTDatasetV1(token_ids, context_length)
