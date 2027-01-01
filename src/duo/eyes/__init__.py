"""One camera over the desk: a picture in, things with their places out. No neural network: printed markers, straight edges,
and the fact that it is known how big everything is.

Which strips of a picture are logs is settled by one sum of 24 measurements with fixed weights. Those were set on 39 labelled pictures of one desk
(tests/eyes/wood_weights.py does it in a minute). With other wood, or in another light, they may have to be set anew, on pictures from there.

    camera    getting a picture, and where a pixel lies on the desk
    tags      blocks with a printed marker on top
    blanks    the same blocks with a blank side up
    wood      bare wooden logs, flat or on their edge. One that stands on its end isn't seen yet
    look      all of them together, over several pictures: this is what everybody else calls
"""
NOT_SEEN = "a log that stands on its end, a cable, a pair of glasses"
"""what no look finds, and every look says so: whoever has such a thing on his desk has to know that an arm will hit it"""
