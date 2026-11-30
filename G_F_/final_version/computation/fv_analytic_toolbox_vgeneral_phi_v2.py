"""fv_analytic_toolbox_vgeneral_phi_v2.py -- the modified Bessel functions
I_nu and K_nu of the free modefunctions

    B^-_i(r) = I_nu(kappa_i r)/r   (regular at r = 0),
    B^+_i(r) = K_nu(kappa_i r)/r   (decaying at r -> inf),
    nu = n + 1,   kappa_i = sqrt(m_i^2 + s2),

as functions of the order nu and of the argument z = kappa_i r: their
logarithms, their logarithmic derivatives and the product I_nu K_nu.  A
library of the h-ODE engine and of the add-on; it reads and writes no file.
nu and z may be numbers or arrays, which are combined entry by entry.

    IK_prod_fv(nu, z)             I_nu(z) K_nu(z)
    dlogI_and_logI(nu, z)         (d ln I_nu/dz, ln I_nu)
    dlogK_and_logK(nu, z)         (d ln K_nu/dz, ln K_nu)
    logI_and_logK_tables(nu, z)   (ln I_nu, ln K_nu)

I_nu grows and K_nu falls exponentially, so the functions work with scipy's
scaled values ive(nu, z) = exp(-z) I_nu(z) and kve(nu, z) = exp(+z) K_nu(z).
At the innermost radii of the high waves (z much smaller than nu) these leave
the range of float64 too (ive falls to 0, kve rises to inf); there the
leading term of the uniform expansion for large order (DLMF 10.41) takes over
(_log_bessel_large_order, _bessel_ratio_large_order).  Its relative error is
1/(12 nu) in I_nu and in K_nu and of order 1/nu^2 in their product and in the
ratios I_{nu+1}/I_nu, K_{nu-1}/K_nu.  In a ratio B_j/B_i of two field
components (the coupling K_ij of the h-ODE) or in a product
K_nu(kappa_i r) I_nu(kappa_j r) the 1/(12 nu) cancels where both factors take
this form; it remains at the few innermost radii where only one of them does.
"""
import numpy as np
from scipy.special import ive, kve


def IK_prod_fv(nu, z):
    """I_nu(z) K_nu(z) for a number or an array z: ive(nu, z) kve(nu, z), in
    which the factors exp(-z) and exp(+z) of the scaled values cancel; where
    that product is not finite and positive, the large-order form
    1/(2 sqrt(nu^2 + z^2))."""
    z = np.asarray(z, float)
    with np.errstate(all='ignore'):
        IK = ive(nu, z) * kve(nu, z)
    return np.where(np.isfinite(IK) & (IK > 0), IK, 0.5 / np.sqrt(nu * nu + z * z))


def _log_bessel_large_order(branch, nu, z):
    """ln I_nu(z) (branch '-') or ln K_nu(z) (branch '+') from the leading
    term of the uniform expansion for large order:
        t = sqrt(nu^2 + z^2),   eta = t + nu ln(z/(nu + t)),
        ln I_nu ~ eta - (1/2) ln(2 pi t),   ln K_nu ~ -eta + (1/2) ln(pi/(2 t))."""
    t = np.hypot(nu, z)
    eta = t + nu * np.log(z / (nu + t))
    return (eta - 0.5 * np.log(2 * np.pi * t)) if branch == '-'\
        else (-eta + 0.5 * np.log(np.pi / (2 * t)))


def _bessel_ratio_large_order(branch, nu, z):
    """I_{nu+1}(z)/I_nu(z) (branch '-') or K_{nu-1}(z)/K_nu(z) (branch '+')
    from the z-derivative of _log_bessel_large_order: with
    t = sqrt(nu^2 + z^2) the ratio is z/(nu + t) - z/(2 t^2) for I_nu and
    z/(nu + t) + z/(2 t^2) for K_nu."""
    t = np.hypot(nu, z)
    return (z / (nu + t) - z / (2.0 * t * t)) if branch == '-'\
        else (z / (nu + t) + z / (2.0 * t * t))


def dlogI_and_logI(nu, z):
    """(d ln I_nu/dz, ln I_nu), with
        d ln I_nu/dz = nu/z + I_{nu+1}(z)/I_nu(z).
    Entry by entry, scipy's scaled value ive(nu, z) is used where it is
    finite and positive, and so is the ratio ive(nu + 1, z)/ive(nu, z);
    otherwise the large-order forms take their place."""
    with np.errstate(all='ignore'):
        I_scaled = ive(nu, z)
        I_ratio = ive(nu + 1, z) / I_scaled
        # in_float64: where ive is finite and positive (elsewhere it has fallen to 0)
        in_float64 = np.isfinite(I_scaled) & (I_scaled > 0.0)
        logI = np.where(in_float64, np.log(I_scaled) + z,
                        _log_bessel_large_order('-', nu, z))
    I_ratio = np.where(in_float64 & np.isfinite(I_ratio) & (I_ratio > 0.0),
                       I_ratio, _bessel_ratio_large_order('-', nu, z))
    return nu / z + I_ratio, logI


def dlogK_and_logK(nu, z):
    """(d ln K_nu/dz, ln K_nu), with
        d ln K_nu/dz = -nu/z - K_{nu-1}(z)/K_nu(z),
    by the same rule with scipy's scaled value kve(nu, z)."""
    with np.errstate(all='ignore'):
        K_scaled = kve(nu, z)
        K_ratio = kve(nu - 1, z) / K_scaled
        # in_float64: where kve is finite and positive (elsewhere it has risen to inf)
        in_float64 = np.isfinite(K_scaled) & (K_scaled > 0.0)
        logK = np.where(in_float64, np.log(K_scaled) - z,
                        _log_bessel_large_order('+', nu, z))
    K_ratio = np.where(in_float64 & np.isfinite(K_ratio) & (K_ratio > 0.0),
                       K_ratio, _bessel_ratio_large_order('+', nu, z))
    return -nu / z - K_ratio, logK


def logI_and_logK_tables(nu, z):
    """(ln I_nu(z), ln K_nu(z)) for an array z: the logarithms that the two
    functions above return.  The add-on forms the free modefunctions and the
    products K_nu(kappa_i r) I_nu(kappa_j r) from these logarithms, because
    I_nu and K_nu themselves can leave the range of float64 where their
    product does not."""
    z = np.asarray(z, float)
    return dlogI_and_logI(nu, z)[1], dlogK_and_logK(nu, z)[1]
