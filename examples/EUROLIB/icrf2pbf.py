#!/usr/bin/env python3
# ----------------------------------
# icrf2pbf.py
#
# Description: Return a 3x3 matrix that transforms positions in inertial 
#    coordinates to positions in body-equator-and-prime-meridian 
#    coordinates (body-fixed).
# 
# Remark: translated from icrf2pbf.m, M. Barker
# ----------------------------------------------------
# Author: Stefano Bertone
# Created: 07-Feb-2019

from numpy import pi
import numpy as np

def icrf2pbf(ET, rotpar):

    # print(rotpar)
    RA0, RA1, RA2 = rotpar['ORIENT']['ra']  # deg, deg/cent, ..
    DEC0, DEC1, DEC2 = rotpar['ORIENT']['dec']  # deg, deg/cent, ..
    W0, W1, W2 = rotpar['ORIENT']['w'] # deg, deg/day, ..

    ## time
    # TODO T = ET / (86400. * 365.25 * 100) # 365.25 days per Julian year
    T = ET / (86400. * 365. * 100)  # sec per Julian century
    d = ET / 86400.
    # print('ET, d, T', ET, d, T)

    ## Pole position
    amplibtmp = np.dot(rotpar['RA_ANGLES']['ampl'], np.transpose([np.sin(np.deg2rad(rotpar['RA_ANGLES']['phase'] + rotpar['RA_ANGLES']['freq'] * t)) for t in T]))
    RA = RA0 + RA1 * T + RA2 * np.square(T) / 2 + amplibtmp

    amplibtmp = np.dot(rotpar['DEC_ANGLES']['ampl'], np.transpose([np.sin(np.deg2rad(rotpar['DEC_ANGLES']['phase'] + rotpar['DEC_ANGLES']['freq'] * t)) for t in T]))
    DEC = DEC0 + DEC1 * T + DEC2 * np.square(T) / 2 + amplibtmp

    ## libration amplitude
    # rpd = pi / 180

    # amplibtmp = w(1)*sin(rpd*(174.791086+4.092335*d)) ...
    #     +w(2)*sin(rpd*(349.582171+8.184670*d)) ...
    #     +w(3)*sin(rpd*(164.373257+12.277005*d)) ...
    #     +w(4)*sin(rpd*(339.164343+16.369340*d)) ...
    #     +w(5)*sin(rpd*(153.955429+20.461675*d));

    ## Longitude of the prime meridian
    # print("prime mer",W0,W1,W2,d, amplibtmp)
    amplibtmp = np.dot(rotpar['W_ANGLES']['ampl'], np.transpose([np.sin(np.deg2rad(rotpar['W_ANGLES']['phase'] + rotpar['W_ANGLES']['freq'] * t)) for t in T]))
    W = W0 + W1 * d + W2 * np.square(d) / 2 + amplibtmp

    # amplibtmp = np.dot(w, np.transpose([np.sin(np.deg2rad(a[:, 0] + a[:, 1] * t)) for t in [d]]))
    # W = W0 + W1 * d + W2 * np.square(d) / 2 + amplibtmp
    # print(W0,d,W,W%360)
    # exit()

    ## Rotation matrix
    # the R1,R2,R3 functions are defined as rotating vectors (rather than
    # rotating coordinate axes).  Hence, we need a minus sign on each angle.
    # see http://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/pck.html%Using%20the%20PCK%20System:%20Overview
    # see http://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/req/rotation.html
    # see http://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/cspice/tipbod_c.html
    ##
    alpha = - np.deg2rad(W)
    M1 = np.reshape(np.hstack([np.column_stack((np.cos(alpha), -np.sin(alpha), np.zeros(W.shape))),
                               np.column_stack((np.sin(alpha), np.cos(alpha), np.zeros(W.shape))),
                               np.column_stack((np.zeros(W.shape), np.zeros(W.shape), np.ones(W.shape)))]), (-1, 3, 3))
    alpha = -(pi / 2 - np.deg2rad(DEC))
    M2 = np.reshape(np.hstack([np.column_stack((np.ones(DEC.shape), np.zeros(DEC.shape), np.zeros(DEC.shape))),
                               np.column_stack((np.zeros(DEC.shape), np.cos(alpha), -np.sin(alpha))),
                               np.column_stack((np.zeros(DEC.shape), np.sin(alpha), np.cos(alpha)))]), (-1, 3, 3))
    alpha = -(pi / 2 + np.deg2rad(RA))
    M3 = np.reshape(np.hstack([np.column_stack((np.cos(alpha), -np.sin(alpha), np.zeros(W.shape))),
                               np.column_stack((np.sin(alpha), np.cos(alpha), np.zeros(W.shape))),
                               np.column_stack((np.zeros(W.shape), np.zeros(W.shape), np.ones(W.shape)))]), (-1, 3, 3))
    #tsipm = 0  # mtimesx(M1,mtimesx(M2,M3));

    # Combine rotations
    tmp = np.einsum('ijk,ikl->ijl', M2, M3)

    return np.einsum('ijk,ikl->ijl', M1, tmp)
