# Copyright 2026 The Earth AI Remote Sensing Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for creating segmentation datasets.

The file defines two classes and a function:
- DatasetConfig: A dataclass that holds all the configuration parameters for
  the dataset.
- SegmentationDataset: A PyTorch Dataset that applies sample-level
  transformations to the data.
- create_data_loader: A function that creates a PyTorch DataLoader for the
  given data and config, which also applies batch-level transformations.

Usage example:

train_data = [
    {"image": image_1, "label": label_1},
    {"image": image_2, "label": label_2},
    ...
]
train_config = DatasetConfig(
    batch_size=8,
    shuffle=True,
    image_size=256,
    num_classes=5,
    random_resize_probability=1.0,
    resize_scale_range=(0.5, 2.0),
    random_flip_probability=0.5,
    random_rotate_probability=1.0,
    rotation_range=(-15.0, 15.0),
    random_cutmix=True,
    cutmix_alpha=0.5,
    mixup_alpha=0.5,
)
train_loader = create_data_loader(train_data, train_config)

test_data = [
    {"image": image_3, "label": label_3},
    {"image": image_4, "label": label_4},
    ...
]
test_config = DatasetConfig(
    batch_size=8,
    image_size=256,
    num_classes=5,
)
test_loader = create_data_loader(test_data, test_config)
"""

import dataclasses
from remote_sensing.models import augmentations
import torch
from torch.utils import data as torch_data
import torchvision


@dataclasses.dataclass
class DatasetConfig:
  """A configuration for a segmentation dataset."""

  # The batch size to use for the data loader. Required.
  batch_size: int

  # The image size to crop/resize the images to. Required.
  image_size: int

  # The number of classes in the segmentation masks. Required.
  num_classes: int

  # The number of channels in the input images.
  num_channels: int = 3

  # Whether to shuffle the data loader.
  shuffle: bool = False

  # The probability of randomly cropping and resizing the images.
  # If not randomly resizing, the images are deterministically resized to the
  # `image_size`.
  random_resize_probability: float = 0.0

  # The range of scales to use for random resizing, if random resizing is
  # applied.
  resize_scale_range: tuple[float, float] = (1.0, 1.0)

  # The probability of randomly flipping the images horizontally.
  random_flip_probability: float = 0.0

  # The probability of randomly rotating the images.
  random_rotate_probability: float = 0.0

  # The range of degrees to use for random rotation, if random rotation is
  # applied.
  rotation_range: tuple[float, float] = (0.0, 0.0)

  # Whether to randomly apply CutMix to the images batch.
  random_cutmix: bool = False

  # The alpha parameter for CutMix.
  cutmix_alpha: float = 0

  # The alpha parameter for MixUp.
  mixup_alpha: float = 0

  # The mean of the normalization for the images.
  normalization_mean: tuple[float, ...] = (0.485, 0.456, 0.406)

  # The standard deviation of the normalization for the images.
  normalization_std: tuple[float, ...] = (0.229, 0.224, 0.225)


class SegmentationDataset(torch_data.Dataset):
  """A dataset for segmentation tasks.

  Takes a given list of samples, and applies transformations to them as defined
  in the given config. Only applies sample-level transformations (i.e., not
  batch-level augmentations such as CutMix).

  The samples are expected to be dictionaries with the following keys:
  - image: The input image, a torch.Tensor of shape (C, H, W) of type float.
    The default mean/std values assume the images are RGB in range [0, 1].
  - label: The segmentation mask, a torch.Tensor of shape (H, W) of type long.

  The output samples are dictionaries with the following keys:
  - image: The input image, a torch.Tensor of shape (C, H, W) of type float.
  - label: The segmentation mask, a torch.Tensor of shape (num_classes, H, W)
    of type float.
  - weight: The weight of the segmentation mask, a torch.Tensor of shape (1, H,
    W) of type float.
  """

  def __init__(
      self,
      data: list[dict[str, torch.Tensor]],
      config: DatasetConfig,
  ):
    self.data = data
    processors = []

    # One-hot encode the labels and add a default 'weight' tensor.
    processors.append(
        augmentations.PrepareSegmentationLabelAndWeight(config.num_classes)
    )

    # Stack the image, label, and weight tensors into a single tensor, so that
    # the next transforms can be applied to all of them in the same way.
    processors.append(augmentations.StackSegmentationImageLabelWeight())

    # Randomly choose between random crop and resize vs deterministic resizing.
    processors.append(
        torchvision.transforms.RandomChoice(
            [
                torchvision.transforms.RandomResizedCrop(
                    size=(config.image_size, config.image_size),
                    interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
                    antialias=True,
                    scale=config.resize_scale_range,
                    ratio=(1.0, 1.0),
                ),
                torchvision.transforms.Resize(
                    size=(config.image_size, config.image_size),
                    interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
                    antialias=True,
                ),
            ],
            p=[
                config.random_resize_probability,
                1.0 - config.random_resize_probability,
            ],
        )
    )

    # Randomly flip the images horizontally.
    processors.append(
        torchvision.transforms.RandomHorizontalFlip(
            p=config.random_flip_probability
        )
    )

    # Randomly rotate the images.
    processors.append(
        torchvision.transforms.RandomApply(
            [
                torchvision.transforms.RandomRotation(
                    degrees=config.rotation_range,
                    interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
                )
            ],
            p=config.random_rotate_probability,
        )
    )

    # Split the image, label, and weight tensors back into separate tensors.
    processors.append(augmentations.SplitSegmentationImageLabelWeight())

    # Normalize the images (applied only to the 'image' tensor).
    processors.append(
        augmentations.ApplyOnField(
            "image",
            torchvision.transforms.Normalize(
                mean=config.normalization_mean, std=config.normalization_std
            ),
        )
    )

    # Check that the image and label tensors have the correct shape, number
    # of channels, and values.
    processors.append(
        augmentations.ValidationCheck(
            num_channels=config.num_channels,
            num_classes=config.num_classes,
        )
    )

    # Compose all the transforms together.
    self.transform = torchvision.transforms.Compose(processors)

  def __len__(self):
    return len(self.data)

  def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
    sample = self.data[index]
    sample = self.transform(sample)
    return sample


def create_data_loader(
    data: list[dict[str, torch.Tensor]], config: DatasetConfig
) -> torch_data.DataLoader:
  """Creates a data loader for a segmentation dataset.

  Applies the transformations defined in the given config to the data.
  Applies both sample-level and batch-level transformations.

  Args:
    data: The data to create the data loader for.
    config: The configuration for the data loader.

  Returns:
    A data loader object for the given data, with all the transformations
    applied.
  """
  if config.random_cutmix:
    batch_transforms = [
        # Stack the image-batch, label-batch, and weight-batch tensors into a
        # single tensor, so that the next batch-level transforms can be applied
        # to all of them in the same way.
        augmentations.StackSegmentationImageLabelWeight(),

        # Randomly apply CutMix and MixUp to the stacked tensor.
        augmentations.SegmentationCutMixAndMixUp(
            config.cutmix_alpha, config.mixup_alpha
        ),

        # Split the image-batch, label-batch, and weight-batch tensors back
        # into separate tensors.
        augmentations.SplitSegmentationImageLabelWeight(),

        # Check that the image-batch, label-batch, and weight-batch tensors
        # have the correct shape, number of channels, and values.
        augmentations.ValidationCheck(
            num_channels=config.num_channels,
            num_classes=config.num_classes,
        ),
    ]
    transform = torchvision.transforms.Compose(batch_transforms)
  else:
    transform = None

  def collate_fn(batch):
    batch = torch_data.default_collate(batch)
    if transform is not None:
      batch = transform(batch)
    return batch

  return torch_data.DataLoader(
      SegmentationDataset(data, config),
      batch_size=config.batch_size,
      shuffle=config.shuffle,
      num_workers=0,
      collate_fn=collate_fn,
  )
