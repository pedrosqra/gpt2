"""Avaliação periódica do modelo durante o treinamento."""

from evaluate import evaluate

def run_validation_if_needed(
    step,
    total_steps,
    validation_steps,
    model,
    val_tokens,
    token_byte_lengths,
    context_length,
    eval_batch_size,
    device,
    train_loss_value,
):
    """Roda avaliação nos marcos de 10%, religa o modo treino e imprime o resumo"""
    if step not in validation_steps:
        return {}
    validation_metrics = evaluate(
        model, 
        val_tokens,
        token_byte_lengths,
        context_length,
        eval_batch_size,
        device
    )
    model.train()
    print(
        f"Passo {step}/{total_steps} | treino {train_loss_value:.4f} | "
        f"validação {validation_metrics['loss']:.4f} | BPB {validation_metrics['bpb']:.4f}",
        flush=True,
    )
    return validation_metrics
