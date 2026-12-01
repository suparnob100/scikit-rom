from skfem.helpers import grad, identity, inv


def deformation_gradient(w):
    dudX = grad(w["displacement"])
    elem_indices = w.get("elem_indices")
    if elem_indices is not None and dudX.shape[-2] != len(elem_indices):
        dudX = dudX[:, :, elem_indices, :]
    F = dudX + identity(dudX)
    return F, inv(F)
