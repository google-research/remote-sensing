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

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np
from remote_sensing.models import segmentation_dataset
import torch


class SegmentationDatasetTest(parameterized.TestCase):

  def test_train_dataset(self):
    data = [
        {
            "image": torch.rand((3, 256, 256)),
            "label": torch.randint(0, 5, (256, 256)),
        }
        for _ in range(100)
    ]
    config = segmentation_dataset.DatasetConfig(
        batch_size=4,
        image_size=128,
        num_classes=5,
        num_channels=3,
        shuffle=True,
        random_resize_probability=0.8,
        resize_scale_range=(0.5, 2.0),
        random_flip_probability=0.5,
        random_rotate_probability=0.8,
        rotation_range=(-15.0, 15.0),
        random_cutmix=True,
        cutmix_alpha=0.5,
        mixup_alpha=0.5,
    )
    data_loader = segmentation_dataset.create_data_loader(data, config)
    batches = list(data_loader)
    self.assertLen(batches, 25)
    for batch in batches:
      image = batch["image"]
      label = batch["label"]
      weight = batch["weight"]
      self.assertEqual(image.shape, (4, 3, 128, 128))
      self.assertEqual(label.shape, (4, 5, 128, 128))
      self.assertEqual(weight.shape, (4, 1, 128, 128))

  def test_test_dataset(self):
    data = [
        {
            "image": torch.rand((3, 256, 256)),
            "label": torch.randint(0, 5, (256, 256)),
        }
        for _ in range(100)
    ]
    config = segmentation_dataset.DatasetConfig(
        batch_size=4,
        image_size=128,
        num_classes=5,
    )
    data_loader = segmentation_dataset.create_data_loader(data, config)
    batches_1 = list(data_loader)
    self.assertLen(batches_1, 25)
    for batch in batches_1:
      image = batch["image"]
      label = batch["label"]
      weight = batch["weight"]
      self.assertEqual(image.shape, (4, 3, 128, 128))
      self.assertEqual(label.shape, (4, 5, 128, 128))
      self.assertEqual(weight.shape, (4, 1, 128, 128))

    # Test that the data loader is deterministic.
    batches_2 = list(data_loader)
    for b1, b2 in zip(batches_1, batches_2):
      np.testing.assert_allclose(b1["image"].numpy(), b2["image"].numpy())
      np.testing.assert_allclose(b1["label"].numpy(), b2["label"].numpy())
      np.testing.assert_allclose(b1["weight"].numpy(), b2["weight"].numpy())


if __name__ == "__main__":
  absltest.main()
