import torch
import torch.nn as nn
import torch.nn.functional as F

class LabelSmoothingLoss(nn.Module):
    def __init__(self, num_classes, smoothing=0.1, ignore_index=-100):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        """
        pred: (batch, seq_len, vocab_size) — raw logits
        target: (batch, seq_len)
        """
        pred = pred.view(-1, self.num_classes)
        target = target.view(-1)

        # mask out <pad>
        mask = target != self.ignore_index
        target = target[mask]
        pred = pred[mask]

        # create smoothed distribution
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)

        return F.kl_div(F.log_softmax(pred, dim=-1), true_dist, reduction="batchmean")
