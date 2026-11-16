import torch, triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)

n = 4096
x, y = torch.rand(n, device="cuda"), torch.rand(n, device="cuda")
out = torch.empty_like(x)
k = add_kernel[(triton.cdiv(n, 1024),)](x, y, out, n, BLOCK=1024)

print(k.asm.keys())

# this dumps the MLIR stages
for stage in ["ttir", "ttgir", "llir", "amdgcn"]:
    open(f"add.{stage}", "w").write(k.asm[stage])