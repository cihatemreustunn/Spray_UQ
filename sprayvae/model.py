"""The conditional VAE. Moved verbatim from 02_train_conditional_vae_embed.py.

Lives here rather than inside the training script so that the seven scripts
which need the class can `import` it, instead of executing the whole training
module through importlib.spec_from_file_location just to reach a class
definition. Architecture, initialisation and the logvar clamp are byte-for-byte
as they were.
"""
import torch
import torch.nn as nn


class CVAEEmbed(nn.Module):
    def __init__(self, latent_dim=12, n_scalars=3, embed_dim=64):
        super().__init__()
        self.latent_dim = latent_dim

        C = [1, 16, 32, 64, 128]
        enc = []
        for i in range(4):
            enc += [nn.Conv2d(C[i], C[i + 1], 4, stride=2, padding=1),
                    nn.BatchNorm2d(C[i + 1]), nn.ReLU(inplace=True)]
        self.enc_conv = nn.Sequential(*enc)          # -> (128, 8, 8)
        self.enc_cond_mlp = nn.Sequential(
            nn.Linear(n_scalars, embed_dim), nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim))
        self.enc_mu = nn.Linear(128 * 8 * 8 + embed_dim, latent_dim)
        self.enc_logvar = nn.Linear(128 * 8 * 8 + embed_dim, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 128 * 8 * 8)
        # projects the scalar condition straight to the same (128,8,8) shape
        # the template's conv tower used to produce -- no spatial structure
        # to preserve for a 3-number input, so a plain MLP is enough.
        self.dec_cond_mlp = nn.Sequential(
            nn.Linear(n_scalars, embed_dim), nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 128 * 8 * 8))

        Cd = [256, 128, 64, 32, 16]  # 256 = 128 (z feat) + 128 (cond feat)
        dec = []
        for i in range(4):
            in_c, out_c = Cd[i], Cd[i + 1]
            last = (i == 3)
            dec += [nn.ConvTranspose2d(in_c, out_c if not last else 1, 4, stride=2, padding=1),
                    nn.BatchNorm2d(out_c) if not last else nn.Identity(),
                    nn.ReLU(inplace=True) if not last else nn.Sigmoid()]
        self.dec_conv = nn.Sequential(*dec)

    def encode(self, im, cond):
        h = self.enc_conv(im).flatten(1)
        c = self.enc_cond_mlp(cond)
        hc = torch.cat([h, c], dim=1)
        mu = self.enc_mu(hc)
        # clamp logvar -- enc_logvar is a raw, unconstrained nn.Linear
        # output, and BOTH reparameterize() (exp(0.5*logvar)) and the KL
        # term in losses.py (logvar.exp()) blow up if it ever lands on a
        # large positive value. Confirmed this actually happens: fold 0's
        # very first training epoch (before any clamp existed) logged
        # train_kl = 1.26e15 -- some dim's logvar landed large-and-positive
        # purely from random init, and only survived (didn't hit literal
        # inf/nan) because clipping happened to rein in that one gradient
        # step in time. That's luck, not a guarantee -- the diagnostic run
        # with latent_dim=4 + free_bits=0.05 (more pressure through a
        # narrower bottleneck) tipped the same mechanism over into an
        # actual nan, which gradient clipping can't fix (it acts on the
        # gradient, computed AFTER a forward pass that had already
        # overflowed). [-10, 10] bounds exp(logvar) to roughly
        # [4.5e-5, 2.2e4] -- nowhere near float32 overflow, while still
        # leaving room for both very confident and very uncertain latents.
        logvar = torch.clamp(self.enc_logvar(hc), min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z, cond):
        zf = self.dec_fc(z).view(-1, 128, 8, 8)
        cf = self.dec_cond_mlp(cond).view(-1, 128, 8, 8)
        return self.dec_conv(torch.cat([zf, cf], dim=1))

    def forward(self, im, cond):
        mu, logvar = self.encode(im, cond)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, cond), mu, logvar
