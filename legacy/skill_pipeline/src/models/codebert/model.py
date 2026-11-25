"""CodeBERT encoder with a one-value regression head."""


def build_model(pretrained):
    import torch
    from transformers import AutoModel

    class Regressor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(pretrained)
            self.head = torch.nn.Linear(self.encoder.config.hidden_size, 1)

        def forward(self, ids, mask):
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            return self.head(hidden[:, 0]).squeeze(-1)

    return Regressor()
