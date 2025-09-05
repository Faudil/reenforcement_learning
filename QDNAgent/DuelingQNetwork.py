import torch
import torch.nn as nn

INTERNAL_FEATURES = 128
INTERNAL_DIMS = 128

class DuelingQNetwork(nn.Module):

    def __init__(self, state_size, action_size, seed):
        super(DuelingQNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)

        # Shared feature learning layers
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, INTERNAL_FEATURES),
            nn.ReLU(),
            nn.Linear(INTERNAL_FEATURES, INTERNAL_FEATURES),
            nn.ReLU()
        )

        self.value_network = nn.Sequential(
            nn.Linear(INTERNAL_FEATURES, INTERNAL_DIMS),
            nn.ReLU(),
            nn.Linear(INTERNAL_DIMS, 1)  # V(s)
        )

        self.advantage_network = nn.Sequential(
            nn.Linear(INTERNAL_FEATURES, INTERNAL_DIMS),
            nn.ReLU(),
            nn.Linear(INTERNAL_DIMS, action_size)  # Advantage(s, a)
        )

    def forward(self, state):
        features = self.feature_layer(state)

        value = self.value_network(features)
        advantages = self.advantage_network(features)

        Q = value + (advantages - advantages.mean(dim=1, keepdim=True))
        return Q