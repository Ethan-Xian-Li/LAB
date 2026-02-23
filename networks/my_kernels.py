#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from collections.abc import Callable

from typing import Any

import inspect
import torch
from botorch.models.approximate_gp import SingleTaskVariationalGP
from botorch.models.gp_regression_mixed import MixedSingleTaskGP
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.kernels.categorical import CategoricalKernel
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
from botorch.utils.datasets import SupervisedDataset
from botorch.utils.transforms import normalize_indices
from botorch.utils.types import _DefaultType, DEFAULT
from gpytorch.constraints import GreaterThan, Interval
from gpytorch.kernels.kernel import Kernel
from gpytorch.kernels.scale_kernel import ScaleKernel
from gpytorch.likelihoods.likelihood import Likelihood
from gpytorch.kernels import MaternKernel

from botorch.utils.transforms import standardize
from botorch.models.utils.inducing_point_allocators import (
    GreedyVarianceReduction,
)


def check_list_of_int(name: str, value):
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list[int], but got {type(value)}")
    if not all(isinstance(d, int) for d in value):
        raise TypeError(f"All elements in {name} must be int")


class MixedSingleTaskVariationalGP(SingleTaskVariationalGP):
    r"""A single-task variational GP model for mixed search spaces.
    
    This a custom GP model implemented by XIAN LI. It is not included in the botorch package.
    Please tell me (seulixian@gmail.com) if any bug exits. 

    This model is similar to `SingleTaskVariationalGP`, but supports mixed search spaces,
    which combine discrete and continuous features, as well as solely discrete
    spaces. It uses a kernel that combines a CategoricalKernel (based on
    Hamming distances) and a regular kernel into a kernel of the form

        K((x1, c1), (x2, c2)) =
            K_cont_1(x1, x2) + K_cat_1(c1, c2) +
            K_cont_2(x1, x2) * K_cat_2(c1, c2)

    where `xi` and `ci` are the continuous and categorical features of the
    input, respectively. The suffix `_i` indicates that we fit different
    lengthscales for the kernels in the sum and product terms.

    Since this model does not provide gradients for the categorical features,
    optimization of the acquisition function will need to be performed in
    a mixed fashion, i.e., treating the categorical features properly as
    discrete optimization variables. We recommend using `optimize_acqf_mixed.`

    Example:
        >>> train_X = torch.cat(
                [torch.rand(20, 2), torch.randint(3, (20, 1))], dim=-1)
            )
        >>> train_Y = (
                torch.sin(train_X[..., :-1]).sum(dim=1, keepdim=True)
                + train_X[..., -1:]
            )
        >>> model = MixedSingleTaskGP(train_X, train_Y, cat_dims=[-1])
    """

    def __init__(
        self,
        cat_dims: list[int],
        train_X: torch.Tensor,
        train_Y: torch.Tensor | None = None,
        temporal_dim: list[int] | None = None,
        use_rbf_in_cont_kernel: bool = True,
        use_dis_kernel: bool = True,
        likelihood: Likelihood | None = None,
        num_inducing: int | None = None,
        outcome_transform: OutcomeTransform | _DefaultType | None = None,
        input_transform: InputTransform | None = None,  # TODO
    ) -> None:
        r"""A single-task variational GP model supporting categorical parameters.

        Args:
        cat_dims (list[int]):
            List of indices corresponding to the columns of the input `X` that should be considered categorical features.
        train_X (torch.Tensor):
            A tensor of shape `batch_shape x n x d` representing training features.
        train_Y (torch.Tensor or None, optional):
            A tensor of shape `batch_shape x n x m` representing training observations. Default is None.
        temporal_dim (list[int] or None, optional):
            List of indices specifying temporal dimensions in the input features.
            If None, no special temporal kernel is applied. Default is None.
        use_rbf_in_cont_kernel (bool, optional):
            Whether to use an RBF kernel for continuous (non-categorical) features.
            Default is True.
        use_dis_kernel (bool, optional):
            Whether to use a discrete kernel for categorical features.
            Default is True.
        likelihood (Likelihood or None, optional):
            A likelihood model. If None, a standard GaussianLikelihood with inferred noise level is used.
            Default is None.
        num_inducing (int or None, optional):
            Number of inducing points to use in the variational approximation.
            If None, a default or heuristic value is used.
            Default is None.
        outcome_transform (OutcomeTransform or _DefaultType or None, optional):
            An outcome transform applied to training data during instantiation and to the posterior during inference.
            If None, a `Standardize` transform is used by default.
            Pass None explicitly to disable outcome transform.
            Default is None.
        input_transform (InputTransform or None, optional):
            An input transform applied during the model's forward pass.
            Only transforms that do not affect categorical dimensions are allowed.
            Default is None.
        """
        
        check_list_of_int("cat_dims", cat_dims)
        if temporal_dim is None:
            temporal_dim = []
        else:
            check_list_of_int("temporal_dim", temporal_dim)
            
        if len(cat_dims) == 0:
            raise ValueError(
                "Must specify categorical dimensions for MixedSingleTaskVariationalGP"
            )
        self._ignore_X_dims_scaling_check = cat_dims
        
        aug_batch_shape = train_X.shape[:-2]
        
        # use the built-in function get_covar_module_with_dim_scaled_prior 
        # to obtain cont_kernel: RBF in default or Matern
        cont_kernel_factory = get_covar_module_with_dim_scaled_prior
        
        if use_dis_kernel:
            # use the built-in CategoricalKernel 
            dis_kernel_factory = CategoricalKernel
        else:
            # use the built-in default RBF kernel in get_covar_module_with_dim_scaled_prior
            dis_kernel_factory = get_covar_module_with_dim_scaled_prior

        dis_kernel_params_pool = dict(
            batch_shape=aug_batch_shape,
            ard_num_dims=len(cat_dims),
            active_dims=cat_dims,
            lengthscale_constraint=GreaterThan(1e-06),
        )
        if inspect.isclass(dis_kernel_factory):
            sig = inspect.signature(dis_kernel_factory.__init__)
        else:
            sig = inspect.signature(dis_kernel_factory)
        selected_dis_kernel_params = {k: v for k, v in dis_kernel_params_pool.items() if k in sig.parameters and v is not None}
         
        d = train_X.shape[-1]
        cat_dims = normalize_indices(indices=cat_dims, d=d)
        temporal_dim = normalize_indices(indices=temporal_dim, d=d)
        all_dims = set(range(d))
        ord_dims = sorted(all_dims - set(cat_dims) - set(temporal_dim))
        
        if len(ord_dims) == 0:
            covar_module = ScaleKernel(
                dis_kernel_factory(**selected_dis_kernel_params)
            )
        else:
            cont_kernel = ScaleKernel(cont_kernel_factory(
                batch_shape=aug_batch_shape,
                ard_num_dims=len(ord_dims),
                active_dims=ord_dims,
                use_rbf_kernel=use_rbf_in_cont_kernel,
            ))

            dis_kernel = ScaleKernel(dis_kernel_factory(**selected_dis_kernel_params))

            sum_kernel = cont_kernel + dis_kernel
            prod_kernel = cont_kernel * dis_kernel

            covar_module = sum_kernel + prod_kernel
        
        if temporal_dim:
            temporal_kernel = TemporalKernel(batch_shape=aug_batch_shape, 
                                             active_dims=temporal_dim)
            covar_module = covar_module * temporal_kernel
        
        input_batch_shape = train_X.shape[:-2]
        inducing_point_allocator = GreedyVarianceReduction()
        
        if num_inducing is None:
            # number of inducing points is 25% the number of data points as a heuristic
            num_inducing = min(int(0.5 * train_X.shape[-2]), 500)
            
        inducing_points = inducing_point_allocator.allocate_inducing_points(
                inputs=train_X,
                covar_module=covar_module,
                num_inducing=num_inducing,
                input_batch_shape=input_batch_shape,
            )    
        
        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            likelihood=likelihood,
            covar_module=covar_module,
            inducing_points=inducing_points,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
        )

    @classmethod
    def construct_inputs(
        cls,
        training_data: SupervisedDataset,
        categorical_features: list[int],
        likelihood: Likelihood | None = None,
    ) -> dict[str, Any]:
        r"""Construct `Model` keyword arguments from a dict of `SupervisedDataset`.

        Args:
            training_data: A `SupervisedDataset` containing the training data.
            categorical_features: Column indices of categorical features.
            likelihood: Optional likelihood used to constuct the model.
        """
        base_inputs = super().construct_inputs(training_data=training_data)
        return {
            **base_inputs,
            "cat_dims": categorical_features,
            "likelihood": likelihood,
        }


class TemporalKernel(Kernel):
    """
    Custom temporal kernel implemented by XIAN LI.
    Please tell me (seulixian@gmail.com) if any bug exits.

    Args:
        rho (float): Parameter controlling the decay of the kernel, default is 0.5.
        active_dims (tuple or list, optional): Specifies which input dimensions to use for the kernel.
        batch_shape (torch.Size, optional): Batch shape for batch kernel computations.
    """

    def __init__(self, rho=0.5, **kwargs):
        super().__init__(**kwargs)
        # Register a learnable raw parameter 'raw_rho' constrained between 0 and 1
        self.register_parameter(name="raw_rho", parameter=torch.nn.Parameter(torch.tensor(rho)))
        self.register_constraint("raw_rho", Interval(1e-3, 0.999))

    @property
    def rho(self):
        # Transform raw_rho to constrained Interval
        return self.raw_rho_constraint.transform(self.raw_rho)

    @rho.setter
    def rho(self, value):
        # Setter to update rho by inverse transforming the constrained value
        self._set_rho(value)

    def _set_rho(self, value):
        # Initialize raw_rho parameter with inverse transform of given rho value
        self.initialize(raw_rho=self.raw_rho_constraint.inverse_transform(value))

    def forward(self, x1, x2=None, diag=False, **params):
        """
        Compute the temporal kernel matrix between inputs x1 and x2.

        Args:
            x1 (Tensor): Input tensor of shape (..., n1, d_temporal)
            x2 (Tensor or None): Input tensor of shape (..., n2, d_temporal). If None, set to x1.
            diag (bool): If True, return only the diagonal elements of the kernel matrix.

        Returns:
            Tensor: Kernel matrix of shape (..., n1, n2) or (..., n1) if diag=True
        """
        if x2 is None:
            x2 = x1

        if diag:
            # When diag=True, kernel diagonal elements are always 1 (distance zero)
            return torch.ones(x1.shape[:-1], device=x1.device, dtype=x1.dtype)

        # Add singleton dimensions for broadcasting:
        # x1_: (..., n1, 1, d_temporal)
        x1_ = x1.unsqueeze(-2)
        # x2_: (..., 1, n2, d_temporal)
        x2_ = x2.unsqueeze(-3)

        # Compute absolute difference along temporal dimension with broadcasting
        # Result shape: (..., n1, n2, d_temporal)
        diff = torch.abs(x1_ - x2_) 

        # # Compute kernel values using formula: (1 - rho)^(diff / 2) with \rho\in[0, 1]
        base = 1 - self.rho
        kernel_val = base.pow(diff / 2)

        # Combine kernel values across temporal dimensions by taking product
        # Result shape: (..., n1, n2)
        kernel_val = kernel_val.prod(dim=-1)

        # The convergence rate of the above formulation may be slow due to the prod operation.
        # We can try the following add-based formulation, with \rho\in[1e-3, 5]
        # dist = diff.sum(dim=-1)
        # kernel_val = torch.exp(-self.rho * dist)

        return kernel_val
    
    
class MixedSingleTaskGPWithTemporal(SingleTaskGP):
    def __init__(
        self,
        train_X: torch.Tensor,
        train_Y: torch.Tensor,
        cat_dims: list[int],
        temporal_dim: list[int] | None = None,
        train_Yvar: torch.Tensor | None = None,
        use_rbf_in_cont_kernel: bool = True,
        likelihood = None,
        outcome_transform = DEFAULT,
        input_transform = None,
    ) -> None:
        
        check_list_of_int("cat_dims", cat_dims)
        if temporal_dim is None:
            temporal_dim = []
        else:
            check_list_of_int("temporal_dim", temporal_dim)
            
        if len(cat_dims) == 0:
            raise ValueError(
                "Must specify categorical dimensions for MixedSingleTaskGPWithTemporal"
            )

        # Normalize temporal_dim indices
        d = train_X.shape[-1]
        temporal_dim_norm = normalize_indices(temporal_dim, d)
        cat_dims_norm = normalize_indices(cat_dims, d)

        # Recompute ord_dims excluding temporal_dim
        ord_dims = sorted(set(range(d)) - set(cat_dims_norm) - set(temporal_dim_norm))
        
        batch_shape = train_X.shape[:-2]

        if len(ord_dims) == 0:
            # If no continuous dimensions left, only use categorical kernel
            covar_module_base = ScaleKernel(
                CategoricalKernel(
                    batch_shape=batch_shape,
                    ard_num_dims=len(cat_dims_norm),
                    active_dims=cat_dims_norm,
                    lengthscale_constraint=GreaterThan(1e-06),
                )
            )
        else:
            # Build continuous kernel on ord_dims
            cont_kernel = ScaleKernel(
                get_covar_module_with_dim_scaled_prior(
                    batch_shape=batch_shape,
                    ard_num_dims=len(ord_dims),
                    active_dims=ord_dims,
                    use_rbf_kernel=use_rbf_in_cont_kernel,
                )
            )
            # Build categorical kernel on cat_dims
            cat_kernel = ScaleKernel(
                CategoricalKernel(
                    batch_shape=batch_shape,
                    ard_num_dims=len(cat_dims_norm),
                    active_dims=cat_dims_norm,
                    lengthscale_constraint=GreaterThan(1e-06),
                )
            )
            
            # Compose kernels as in MixedSingleTaskGP but exclude temporal_dim from ord_dims
            sum_kernel = cont_kernel + cat_kernel
            prod_kernel = cont_kernel * cat_kernel

            covar_module_base = sum_kernel + prod_kernel

        if temporal_dim:
            # Build temporal kernel on temporal_dim
            # temporal_kernel = MaternKernel(
            #     nu=0.5,
            #     batch_shape=batch_shape,
            #     active_dims=temporal_dim_norm,
            # )

            # temporal_kernel.initialize(lengthscale = 1.0)
            # temporal_kernel.register_constraint("raw_lengthscale", Interval(0.5, 10.0))

            temporal_kernel = TemporalKernel(
                batch_shape=batch_shape,
                active_dims=temporal_dim_norm,
            )

            covar_module = covar_module_base * temporal_kernel
        else:
            covar_module = covar_module_base

        # Initialize parent class as usual
        super().__init__(
        train_X=train_X,
        train_Y=train_Y,
        train_Yvar=train_Yvar,
        likelihood=likelihood,
        covar_module=covar_module,
        outcome_transform=outcome_transform,
        input_transform=input_transform,
        )
            
