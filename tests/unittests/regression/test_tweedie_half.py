# Copyright The Lightning team.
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
import pytest
import torch

from torchmetrics.functional.regression.tweedie_deviance import tweedie_deviance_score
from torchmetrics.regression.tweedie_deviance import TweedieDevianceScore


@pytest.mark.parametrize("size", [1, 4096, 70000])
def test_gamma_fp16_finite_mean(size):
    preds = torch.full((size,), 128.0, dtype=torch.float16)
    target = torch.full_like(preds, 1 / 1024)
    reference = tweedie_deviance_score(preds.double(), target.double(), power=2)
    score = tweedie_deviance_score(preds, target, power=2)
    torch.testing.assert_close(score, reference.half())
    metric = TweedieDevianceScore(power=2)
    metric.update(preds, target)
    torch.testing.assert_close(metric.compute(), reference.float())
