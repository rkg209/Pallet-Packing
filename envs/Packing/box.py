class Box:
    """A placed item on the pallet, storing dimensions, position and weight."""

    def __init__(self, length, width, height, x, y, z, weight=0.0):
        self.size_x = length
        self.size_y = width
        self.size_z = height
        self.pos_x  = x
        self.pos_y  = y
        self.pos_z  = z
        self.weight = weight