"""Where every moment of a video lies in a dub, from the waveforms themselves.

``pcm``     each track decoded once, kept as samples
``wave``    one track's waveform found in the other's: the evidence
``mapper``  from that evidence to the map: speed, stretches, cuts, gaps
``planner`` the map written as the plan the rest of the app works from
"""
