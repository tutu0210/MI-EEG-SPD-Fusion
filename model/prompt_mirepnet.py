# model/prompt_mirepnet.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptGenerator(nn.Module):
    def __init__(self, embed_dim=256, prompt_len=10, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.prompt_len = prompt_len

        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, prompt_len * embed_dim)
        )

        self.prompt_pos = nn.Parameter(torch.zeros(1, prompt_len, embed_dim))
        nn.init.normal_(self.prompt_pos, std=0.02)

    def forward(self, h):
        # h: [1, 256]
        p = self.net(h)
        p = p.view(-1, self.prompt_len, self.embed_dim)
        p = p + self.prompt_pos
        return p


class PromptMIRepNet(nn.Module):
    def __init__(
        self,
        mirepnet,
        num_classes=3,
        prompt_len=10,
        embed_dim=256,
        dropout=0.1,
        lambda_prompt=1e-4
    ):
        super().__init__()

        # 直接复用原 MIRepNet 的 embedding 和 transformer
        self.embedding = mirepnet.embedding
        self.transformer = mirepnet.transformer

        self.prompt_len = prompt_len
        self.lambda_prompt = lambda_prompt

        # 冻结 MIRepNet backbone
        for p in self.embedding.parameters():
            p.requires_grad = False
        for p in self.transformer.parameters():
            p.requires_grad = False

        self.prompt_generator = PromptGenerator(
            embed_dim=embed_dim,
            prompt_len=prompt_len,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )

    def train(self, mode=True):
        super().train(mode)
        # frozen backbone 永远保持 eval，防止 BN/dropout 乱动
        self.embedding.eval()
        self.transformer.eval()
        return self

    @torch.no_grad()
    def extract_support_features(self, x_support):
        tokens = self.embedding(x_support)
        out = self.transformer(tokens)
        feat = out.mean(dim=1)
        return feat

    def generate_prompt(self, x_support):
        support_feat = self.extract_support_features(x_support)
        h_s = support_feat.mean(dim=0, keepdim=True)
        prompt = self.prompt_generator(h_s)
        return prompt

    def forward_query(self, x_query, prompt):
        B = x_query.size(0)

        tokens = self.embedding(x_query)

        prompt = prompt.repeat(B, 1, 1)

        z = torch.cat([prompt, tokens], dim=1)

        # 注意：这里不能 torch.no_grad()
        # backbone 参数冻结，但梯度要能从 loss 传回 prompt_generator
        out = self.transformer(z)

        eeg_out = out[:, self.prompt_len:, :]
        feat = eeg_out.mean(dim=1)

        logits = self.classifier(feat)
        return logits

    def forward_episode(self, x_support, y_support, x_query, y_query):
        prompt = self.generate_prompt(x_support)
        logits = self.forward_query(x_query, prompt)

        ce_loss = F.cross_entropy(logits, y_query)
        prompt_reg = torch.mean(prompt ** 2)

        loss = ce_loss + self.lambda_prompt * prompt_reg
        return logits, loss
