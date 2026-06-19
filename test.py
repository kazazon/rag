import torch

x = torch.rand(10000, 10000).cuda()
y = torch.mm(x, x)

print("done")