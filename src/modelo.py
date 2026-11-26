import torch.nn as nn

class TicketMLP(nn.Module):
    def __init__(self, input_dim: int, num_categorias: int, num_urgencias: int):
        super().__init__()
        # Camada oculta compartilhada para extração de padrões
        self.camada_oculta = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        # Duas cabeças de saída (Multi-Task)
        self.saida_categoria = nn.Linear(32, num_categorias)
        self.saida_urgencia = nn.Linear(32, num_urgencias)

    def forward(self, x):
        features = self.camada_oculta(x)
        logits_cat = self.saida_categoria(features)
        logits_urg = self.saida_urgencia(features)
        return logits_cat, logits_urg