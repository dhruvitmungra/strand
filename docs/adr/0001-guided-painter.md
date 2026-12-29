# 1. A 3D guide plus a small painting network

**Status:** accepted, December 2026

## Context

Hair must look real, stay fixed to the head and run live in a phone browser at no running cost.

- Drawing 3D hair over video is fast but tends to look like a wig, and cannot remove existing hair.
- Large image models look good but take seconds per picture and need a server.

## Decision

A rough 3D hair shape, locked to the tracked head, tells a small network where hair goes, its
colour, depth and strand direction. The network paints that area and removes existing hair.

Training uses real photos as the answer key: hide the hair of someone who already has the style and
learn to restore it. A larger model fills gaps such as rarer styles and lighting.

## Consequences

- Head tracking gives steady placement, so the network does not have to invent it per frame.
- The network does not receive its own previous output and does not predict a warping field. Steady
  video comes from smoothing the pose and from training. This also keeps the design apart from one
  method described in US patent 12,646,308. That is an engineering note, not legal advice.
- Each style needs a 3D shape as well as training pictures.
- Full profile, long hair and hands in hair will be weaker.
