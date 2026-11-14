import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModernBertPaperConfig
from .initialization import init_modernbert_weights
from .model import ModernBertPaperModel 


class ModernBertPaperForSequenceClassification(nn.Module):
    """Encoder -> pool -> head (dense -> GELU -> LayerNorm) -> dropout -> classifier.

    The layer names `model.*`, `head_dense`, `head_norm` are the same as in the MLM model, so a
    pretrained MLM checkpoint fills everything except `classifier` - exactly what Hugging Face
    ModernBertForSequenceClassification does (it also reuses the pretrained MLM head).
    num_labels == 1 means regression (STS-B, MSE loss); otherwise cross-entropy.
    """    

    def __init__(self, config: ModernBertPaperConfig):
        super().__init__()
        if config.classifier_pooling not in ("mean", "cls"):
            raise ValueError("classifier_pooling must be 'mean' or 'cls'")
        self.config = config
        self.model = ModernBertPaperModel(config)
        self.head_dense = nn.Linear(config.hidden_size, config.hidden_size, bias=config.head_pred_bias)
        self.head_act = nn.GELU() if config.head_pred_act.lower() == "gelu" else nn.Identity()
        self.head_norm = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, bias=config.norm_bias) 
            if config.head_pred_norm 
            else nn.Identity()
        )
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        init_modernbert_weights(self, config)

    def pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
        """[B, S, H] -> [B, H]. Mean pooling must skip padding, or padded rows would get different vectors."""
        if self.config.classifier_pooling == "cls":
            return hidden[:, 0]  # first token is [CLS]
        if attention_mask is None:
            return hidden.mean(dim=1)
        m = attention_mask.unsqueeze(-1)  # [B, S] -> [B, S, 1]
        return (hidden * m).sum(dim=1) / m.sum(dim=1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, 
                labels: torch.Tensor | None = None):
                
        hidden = self.model(input_ids, attention_mask=attention_mask)  # [B,S] -> [B,S,H]
        pooled = self.head_norm(self.head_act(self.head_dense(self.pool(hidden, attention_mask))))  # [B,S,H] -> [B,H]
        logits = self.classifier(self.dropout(pooled))  # [B,H] -> [B,num_labels]

        loss = None
        if labels is not None:
            if self.config.num_labels == 1:
                loss = F.mse_loss(logits.squeeze(-1).float(), labels.float())  # regression
            else:
                loss = F.cross_entropy(logits.float(), labels.long())

        return {"logits": logits, "loss": loss}

    