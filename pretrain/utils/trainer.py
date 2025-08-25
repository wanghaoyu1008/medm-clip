import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import Trainer, TrainingArguments
from typing import Optional, Dict, Any

def cls_compute_metrics(eval_pred):
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    preds = (logits >= 0.5).astype(int)
    hamming_acc = accuracy_score(labels, preds)
    f1_micro = f1_score(labels, preds, average="micro")
    return {"hamming_accuracy": hamming_acc, "f1_micro": f1_micro}

def compute_metrics(eval_pred):
    preds = eval_pred.predictions
    labels = eval_pred.label_ids
    correct = (preds == labels).sum()
    total = labels.size
    acc = correct / total
    return {"accuracy": acc}

def cls_preprocess_logits_for_metrics(logits, labels):
    return logits

def preprocess_logits_for_metrics(logits, labels):
    preds = torch.argmax(logits, dim=-1)
    return preds

class CustomTrainer(Trainer):
    def __init__(
        self,
        vt = 0.7,
        v2d = 0.1,
        vi = 0.2,
        *args,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.vt = vt
        self.v2d = v2d
        self.vi = vi

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False,
    ) -> torch.Tensor:
        outputs = model(**inputs)
        
        total_loss = outputs.loss
        loss_3d = getattr(outputs, "loss_3d", None)
        loss_2d = getattr(outputs, "loss_2d", None)
        loss_i = getattr(outputs, "loss_i", None)
        
        # Log all available losses
        self._log_losses(total_loss, loss_3d, loss_2d, loss_i)
        
        return (total_loss, outputs) if return_outputs else total_loss

    def _log_losses(
        self, 
        total_loss: torch.Tensor, 
        loss_3d: Optional[torch.Tensor] = None,
        loss_2d: Optional[torch.Tensor] = None,
        loss_i: Optional[torch.Tensor] = None
    ):
        """Log all available losses at the current step"""
        if self.state.global_step % self._get_log_interval() == 0:
            log_dict = {"loss/total": total_loss.item()}
            
            if loss_3d is not None:
                log_dict["loss/loss_3d"] = loss_3d.item()
            if loss_2d is not None:
                log_dict["loss/loss_2d"] = loss_2d.item()
            if loss_i is not None:
                log_dict["loss/loss_i"] = loss_i.item()
            
            self.log(log_dict)
    
    def _get_log_interval(self) -> int:
        """Get the logging interval"""
        if isinstance(self.args.logging_steps, float):
            return max(1, int(self.state.max_steps * self.args.logging_steps))
        return self.args.logging_steps