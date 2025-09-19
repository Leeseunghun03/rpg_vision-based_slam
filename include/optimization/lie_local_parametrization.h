/* This file is part of RPG vision-based SLAM.
Copyright (C) 2022 Giovanni Cioffi <cioffi at ifi dot uzh dot ch>
(Robotics and Perception Group, University of Zurich, Switzerland).

This file is subject to the terms and conditions defined in the file
'LICENSE', which is part of this source code package.
*/

/*
This code is from:
https://gitlab.com/VladyslavUsenko/basalt-headers/-/blob/master/include/basalt/spline/ceres_local_param.hpp
*/

#pragma once

#include <ceres/ceres.h>
#include <sophus/se3.hpp>

namespace gvi_fusion
{

  /// @brief Local parametrization for ceres that can be used with Sophus Lie
  /// group implementations.
  template <class Groupd>
  class LieManifold : public ceres::Manifold
  {
  public:
    using Tangentd = typename Groupd::Tangent;

    int AmbientSize() const override { return Groupd::num_parameters; }
    int TangentSize() const override { return Groupd::DoF; }

    // Plus: X_plus_delta = X * exp(delta)
    bool Plus(const double *x_raw,
              const double *delta_raw,
              double *x_plus_delta_raw) const override
    {
      Eigen::Map<const Groupd> X(x_raw);
      Eigen::Map<const Tangentd> dx(delta_raw);
      Eigen::Map<Groupd> Xp(x_plus_delta_raw);
      Xp = X * Groupd::exp(dx);
      return true;
    }

    // d/d(delta) [ X * exp(delta) ] at delta=0  →  (ambient x tangent)
    bool PlusJacobian(const double *x_raw,
                      double *jacobian_raw) const override
    {
      Eigen::Map<const Groupd> X(x_raw);
      Eigen::Map<Eigen::Matrix<double,
                               Groupd::num_parameters,
                               Groupd::DoF,
                               Eigen::RowMajor>>
          J(jacobian_raw);
      J = X.Dx_this_mul_exp_x_at_0();
      return true;
    }

    // Minus: d = log(X^{-1} * Y)
    bool Minus(const double *y_raw,
               const double *x_raw,
               double *y_minus_x_raw) const override
    {
      Eigen::Map<const Groupd> Y(y_raw);
      Eigen::Map<const Groupd> X(x_raw);
      Eigen::Map<Tangentd> d(y_minus_x_raw);
      d = (X.inverse() * Y).log();
      return true;
    }

    // ∂/∂Y Minus(Y, X) at Y=X  →  (tangent x ambient)
    bool MinusJacobian(const double *x_raw,
                       double *jacobian_raw) const override
    {
      Eigen::Map<const Groupd> X(x_raw);

      // J_plus : (ambient x tangent)
      const Eigen::Matrix<double,
                          Groupd::num_parameters,
                          Groupd::DoF>
          Jplus = X.Dx_this_mul_exp_x_at_0();

      // J_minus : (tangent x ambient)
      const Eigen::Matrix<double,
                          Groupd::DoF,
                          Groupd::num_parameters>
          Jminus =
              Jplus.completeOrthogonalDecomposition().pseudoInverse();

      Eigen::Map<Eigen::Matrix<double,
                               Groupd::DoF,
                               Groupd::num_parameters,
                               Eigen::RowMajor>>
          J(jacobian_raw);
      J = Jminus;
      return true;
    }
  };

} // namespace gvi_fusion
