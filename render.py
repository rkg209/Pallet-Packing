"""Live/offscreen 3D visualisation of the pallet packing sequence via VTK."""

import datetime
import os
import time
from typing import List

import vtk

# Colour palette — items cycle through categories, then shades within each
_COLOURS = {
    'Reds':     ['coral', 'coral_light', 'hot_pink', 'light_salmon',
                 'pink', 'pink_light', 'raspberry', 'rose_madder', 'salmon'],
    'Oranges':  ['cadmium_orange', 'cadmium_red_light', 'carrot',
                 'dark_orange', 'mars_orange', 'mars_yellow', 'orange',
                 'orange_red', 'yellow_ochre'],
    'Yellows':  ['aureoline_yellow', 'banana', 'cadmium_lemon',
                 'cadmium_yellow', 'cadmium_yellow_light', 'gold',
                 'goldenrod', 'goldenrod_dark', 'goldenrod_light',
                 'goldenrod_pale', 'light_goldenrod', 'melon',
                 'yellow', 'yellow_light'],
    'Greens':   ['chartreuse', 'chrome_oxide_green', 'cinnabar_green',
                 'cobalt_green', 'emerald_green', 'forest_green',
                 'green_dark', 'green_pale', 'green_yellow', 'lawn_green',
                 'lime_green', 'mint', 'olive', 'olive_drab',
                 'olive_green_dark', 'permanent_green', 'sap_green',
                 'sea_green', 'sea_green_dark', 'sea_green_medium',
                 'sea_green_light', 'spring_green', 'spring_green_medium',
                 'terre_verte', 'viridian_light', 'yellow_green'],
    'Cyans':    ['aquamarine', 'aquamarine_medium', 'cyan', 'cyan_white',
                 'turquoise', 'turquoise_dark', 'turquoise_medium',
                 'turquoise_pale'],
    'Blues':    ['alice_blue', 'blue_light', 'blue_medium',
                 'cadet', 'cobalt', 'cornflower', 'cerulean', 'dodger_blue',
                 'indigo', 'manganese_blue', 'midnight_blue', 'navy',
                 'peacock', 'powder_blue', 'royal_blue', 'slate_blue',
                 'slate_blue_dark', 'slate_blue_light', 'slate_blue_medium',
                 'sky_blue', 'sky_blue_light', 'steel_blue', 'steel_blue_light',
                 'turquoise_blue', 'ultramarine'],
    'Magentas': ['blue_violet', 'magenta', 'orchid', 'orchid_dark',
                 'orchid_medium', 'plum', 'purple', 'purple_medium',
                 'ultramarine_violet', 'violet', 'violet_dark',
                 'violet_red_medium', 'violet_red_pale'],
}
_COLOUR_KEYS = list(_COLOURS.keys())


class VTKRender:
    """
    Interactive VTK visualiser for pallet packing.
    Each placed item flashes red then settles to a unique colour
    cycling through the palette above.
    """

    def __init__(
        self,
        container_size: List[int],
        win_size: List[int] = (600, 600),
        auto_render: bool = True,
    ) -> None:
        self.container_size = container_size
        self.auto_render    = auto_render
        self._item_idx      = 0
        self._colours       = vtk.vtkNamedColors()

        self._renderer = vtk.vtkRenderer()
        self._renderer.SetBackground(1.0, 1.0, 1.0)

        self._window = vtk.vtkRenderWindow()
        self._window.SetWindowName('Packing Visualisation')
        self._window.SetSize(win_size[0], win_size[1])
        self._window.AddRenderer(self._renderer)

        self._interactor = vtk.vtkRenderWindowInteractor()
        self._interactor.SetRenderWindow(self._window)

        cam = vtk.vtkCamera()
        s   = max(container_size)
        cam.SetPosition(2.5 * s, -2.0 * s, 2.0 * s)
        cam.SetViewUp(0, 0, 1.5 * s)
        self._renderer.SetActiveCamera(cam)

        self._add_axes()
        self._add_container()

        self._interactor.Initialize()
        self._window.Render()
        time.sleep(0.5)

    def _add_axes(self) -> None:
        axes = vtk.vtkAxesActor()
        t    = vtk.vtkTransform()
        t.Translate(*[-0.5 * d for d in self.container_size])
        axes.SetUserTransform(t)
        sigma = 0.1
        axes.SetTotalLength(
            self.container_size[0] + sigma * self.container_size[2],
            self.container_size[1] + sigma * self.container_size[2],
            (1 + sigma) * self.container_size[2],
        )
        axes.SetNormalizedShaftLength(1, 1, 1)
        axes.SetNormalizedTipLength(0.05, 0.05, 0.05)
        axes.AxisLabelsOff()
        self._renderer.AddActor(axes)

    def _add_container(self) -> None:
        src = vtk.vtkCubeSource()
        src.SetXLength(self.container_size[0])
        src.SetYLength(self.container_size[1])
        src.SetZLength(self.container_size[2])
        src.SetCenter(0, 0, 0)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(src.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(1.0, 1.0, 1.0)
        actor.GetProperty().SetRepresentationToWireframe()
        self._renderer.AddActor(actor)

    def add_item(self, item_size: List[int], item_pos: List[int]) -> None:
        """Place one item, flash red then settle to palette colour."""
        src = vtk.vtkCubeSource()
        src.SetXLength(item_size[0])
        src.SetYLength(item_size[1])
        src.SetZLength(item_size[2])
        src.SetCenter([
            -0.5 * self.container_size[i] + 0.5 * item_size[i] + item_pos[i]
            for i in range(3)
        ])
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(src.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(self._colours.GetColor3d('red'))
        actor.GetProperty().EdgeVisibilityOn()
        self._renderer.AddActor(actor)

        time.sleep(0.5)
        self._window.Render()

        # settle to palette colour
        cat   = _COLOUR_KEYS[self._item_idx % len(_COLOUR_KEYS)]
        shade = (self._item_idx // len(_COLOUR_KEYS)) % len(_COLOURS[cat])
        actor.GetProperty().SetColor(
            self._colours.GetColor3d(_COLOURS[cat][shade])
        )
        self._window.Render()
        time.sleep(0.3)

        self._item_idx += 1
        if not self.auto_render:
            self.hold_on()

    def hold_on(self) -> None:
        """Block and show the interactive window."""
        self._interactor.Start()

    def save_img(self) -> None:
        """Save current view as a timestamped PNG."""
        path = os.path.join('images', 'tmp')
        os.makedirs(path, exist_ok=True)
        name = datetime.datetime.now().strftime('%Y.%m.%d-%H-%M-%S.%f') + '.png'
        f    = vtk.vtkWindowToImageFilter()
        f.SetInput(self._window)
        f.Update()
        w = vtk.vtkPNGWriter()
        w.SetFileName(os.path.join(path, name))
        w.SetInputConnection(f.GetOutputPort())
        w.Write()
