import base64
from pathlib import Path
import random
import cv2
import numpy as np
import pandas as pd
import matplotlib as mpl
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Optional, List, Union

from uniaims.engine.results import EMData
from uniaims.analysis.metrics import PARTICLE_AVAILABLE_METRICS, FIBRE_AVAILABLE_METRICS


class ParticleDrawer():
    def __init__(self, cmap='plasma'):
        self.drawable_field = [k for k in PARTICLE_AVAILABLE_METRICS.keys()] + \
            [k for k in FIBRE_AVAILABLE_METRICS.keys()]
        self.cmap = mpl.colormaps.get_cmap(cmap).reversed()

    def get_base_figure(self, img: np.ndarray) -> go.Figure:
        h, w, *_ = img.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        fig = px.imshow(img_rgb, binary_string=True)
        fig.update_traces(hoverinfo='none', hovertemplate=None)
        fig.update_xaxes(visible=False, range=[0, w])
        fig.update_yaxes(visible=False, range=[h, 0])
        fig.update_layout(
            margin=dict(l=0, r=0, b=0, t=0),
            template='none',
            dragmode='pan'
        )
        return fig

    def draw_particles(self,
                       emdata: EMData,
                       ignore_edge,
                       ignore_invalid,
                       color="random",
                       opacity=0.6,
                       metrics_type="particle",
                       draw_overlay=True,
                       draw_scalebar=True,
                       draw_particle=True
                       ) -> go.Figure:
        assert color in [None, "random"] + self.drawable_field

        fig = self.get_base_figure(emdata.img)
        filter_data = emdata.filter_data(ignore_edge, ignore_invalid)
        if color in self.drawable_field:
            data = np.array([x[color] for x in emdata.metrics(filter_data, metrics_type)])

        if draw_overlay:
            self._draw_overlays(fig, emdata.scalebar.overlays)
        if draw_scalebar:
            self._draw_scalebar(fig, emdata.scalebar.bar_rect, emdata.scalebar.text_rect,
                                emdata.scalebar.value, emdata.scalebar.unit)
        if draw_particle:
            for idx, particle in enumerate(filter_data):
                points = particle.polygon
                if color is None:
                    fill_color = None
                    self._draw_particle(fig, points, fill_color=fill_color, opacity=opacity)
                    continue
                fill_color = random.random() if color == "random" else (
                    data[idx] - data.min()) / (data.max() - data.min() + 1e-7)
                fill_color = self.cmap(fill_color)
                fill_color = fill_color[:3] + (opacity,)
                fill_color = f'rgba{fill_color}'
                self._draw_particle(fig, points, fill_color=fill_color, opacity=opacity)
        return fig

    def draw_metrics(self, emdata: EMData, ignore_edge, ignore_invalid, field, metrics_type="particle", image_fig=None) -> go.Figure:
        assert field in self.drawable_field
        filter_data = emdata.filter_data(ignore_edge, ignore_invalid)
        metric = emdata.metrics(filter_data, metrics_type)
        data = [x[field] for x in metric]
        df = pd.DataFrame({field: data})
        fig = make_subplots(rows=2,
                            cols=2,
                            vertical_spacing=0.12,
                            horizontal_spacing=0.08,
                            subplot_titles=("", f"Distribution Histogram of {field}", "Segmentation Result", f"Distribution Violin Plot of {field}"))

        # 1. stats
        stats = self.calculate_stats(np.array(data))
        for k, v in stats.items():
            if v is None:
                stats[k] = 0

        unit = '--'

        if metrics_type == "particle":
            AVAILABLE_METRICS = PARTICLE_AVAILABLE_METRICS
        elif metrics_type == "fibre":
            AVAILABLE_METRICS = FIBRE_AVAILABLE_METRICS

        if AVAILABLE_METRICS[field] == 1:
            unit = emdata.scalebar.unit if emdata.scalebar.unit is not None else "pixel"
        if AVAILABLE_METRICS[field] > 1:
            unit = emdata.scalebar.unit if emdata.scalebar.unit is not None else "pixel" + \
                f'<sup>{AVAILABLE_METRICS[field]}</sup>'

        col1key = ['Total Particles', 'Mean', 'Std Dev', 'Max', 'Min']
        col2key = ['P0', 'P10', 'P50', 'P90', 'P100']
        texts = [f'Summary ({unit}):', '']
        for k1, k2 in zip(col1key, col2key):
            if k1 == 'Total Particles':
                texts.append(f'{"Count":<7s} : {stats[k1]:<9d} {k2:<4s} : {stats[k2]:.2f}')
                continue
            texts.append(f'{k1:<7s} : {stats[k1]:<9.2f} {k2:<4s} : {stats[k2]:.2f}')
        text = '<br>'.join(texts)
        fig.add_annotation(
            dict(
                font=dict(color='black', size=15,
                          family="monospace"),
                x=-0.8,
                y=0.2,
                showarrow=False,
                text=text,
                textangle=0,
                xanchor='left',
                xref="paper",
                yref="paper", align="left"
            ),
            row=1, col=1
        )
        fig.update_xaxes(showgrid=False, zeroline=False, visible=False, range=[-1, 1], row=1, col=1)
        fig.update_yaxes(showgrid=False, zeroline=False, visible=False, range=[-1, 1], row=1, col=1)
        # 2. image
        if image_fig is None:
            image_fig = self.draw_particles(emdata, ignore_edge, ignore_invalid, metrics_type=metrics_type, color=field, draw_overlay=False)

        def matplotlib_to_plotly(cmap, pl_entries):
            h = 1.0 / (pl_entries - 1)
            pl_colorscale = []
            for k in range(pl_entries):
                C = list(map(np.uint8, np.array(cmap(k * h)[:3]) * 255))
                pl_colorscale.append([k * h, 'rgb' + str((C[0], C[1], C[2]))])
            return pl_colorscale

        if len(filter_data) > 0 and field in self.drawable_field:
            max_value = np.ceil(np.array(data).max())
            cscale = matplotlib_to_plotly(self.cmap, 255)
            colorbar_trace = go.Scatter(x=[None],
                                        y=[None],
                                        mode='markers',
                                        marker=dict(
                colorscale=cscale,
                showscale=True,
                cmin=0,
                cmax=max_value,
                colorbar=dict(thickness=15, tickvals=[1, max_value // 2, max_value - 1], ticktext=[
                              1, max_value // 2, max_value - 1], outlinewidth=0, tickfont=dict(size=30))
            ),
                hoverinfo='none'
            )
            image_fig['layout']['showlegend'] = False
            image_fig.add_trace(colorbar_trace)

        exported_h = max(emdata.height // 4, 800)
        exported_w = int(exported_h * emdata.width / emdata.height * 1.1)
        image_bytes = image_fig.to_image(
            format='png', height=exported_h, width=exported_w, scale=1.0)
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        # with open('output_image.png', 'wb') as file:
        #     file.write(image_bytes)
        image_src = 'data:image/png;base64,{}'.format(image_base64)
        fig.add_trace(
            go.Image(source=image_src),
            row=2,
            col=1
        )
        fig.update_xaxes(showgrid=False, zeroline=False, visible=False, row=2, col=1)
        fig.update_yaxes(showgrid=False, zeroline=False, visible=False, row=2, col=1)

        # 3. hist
        xbins = self.calculate_xbins(df[field])
        fig.append_trace(go.Histogram(x=df[field], xbins=xbins, marker=dict(color='blue')), row=1, col=2)
        fig.update_xaxes(title_text=f"{field} / {unit}", row=1, col=2)
        # 4. violin
        fig.append_trace(go.Violin(x=df[field], points='all', line=dict(color='blue'), name=''), row=2, col=2)
        fig.update_xaxes(title_text=f"{field} / {unit}", row=2, col=2)
        fig.update_yaxes(title_text="", row=2, col=2)

        fig.update_layout(height=800, width=1200, title_text='Distribution Statistics of ' + field +
                          f" for Image {Path(emdata.file_name).stem}", showlegend=False, margin=dict(l=20, r=20, t=50, b=10))
        return fig

    def _get_rect(self, rect, color):
        x0, y0, x1, y1 = rect
        shape = {
            'visible': True,
            'showlegend': False,
            'type': 'rect',
            'x0': x0,
            'y0': y0,
            'x1': x1,
            'y1': y1,
            'line': {
                    'color': color,
                    'width': 2,
                    'dash': 'solid',
            },
            'xref': 'x',
            'yref': 'y',
        }
        return shape

    def _draw_scalebar(self, fig, bar_rect, text_rect, bar_value, unit) -> None:
        if bar_rect is not None:
            shape = self._get_rect(bar_rect, 'magenta')
            fig.add_shape(**shape)
        if text_rect is not None:
            shape = self._get_rect(text_rect, 'lime')
            fig.add_shape(**shape)
        if bar_value is not None:
            text = "{} {}".format(bar_value, unit)
            fig.add_annotation(
                x=text_rect[0],
                y=text_rect[1],
                text=text,
                ax=0,
                ay=-10,
                font=dict(
                    family="Arial",
                    size=(text_rect[3] - text_rect[1]) // 2,
                    color="lime"
                ),
                xref="x",
                yref="y",
            )

    def _draw_overlays(self, fig, overlays):
        for overlay in overlays:
            shape = self._get_rect(overlay, 'Cyan')
            fig.add_shape(**shape)

    def _draw_particle(
        self,
        fig,
        trace: List[List[float]],
        line_color: str = 'yellow',
        line_width: int = 2,
        fill: str = 'toself',
        fill_color: str = None,
        opacity: float = 0.6,
        text: str = ""
    ) -> None:
        x_coords, y_coords = zip(*trace)
        x_coords, y_coords = list(x_coords), list(y_coords)
        x_coords.append(x_coords[0]), y_coords.append(y_coords[0])
        scatter = {
            'x': x_coords,
            'y': y_coords,
            'mode': 'lines',
            'line': {
                'color': line_color,
                'width': line_width,
            },
            'fill': fill,
            'showlegend': False,
            'opacity': opacity,
            'hoverinfo': 'none',
            'fillcolor': fill_color
        }
        fig.add_scatter(**scatter)
        x_coords, y_coords = np.array(x_coords), np.array(y_coords)
        if len(text) > 0:
            fig.add_annotation(x=(x_coords.max() + x_coords.min()) // 2, y=(y_coords.max() + y_coords.min()) // 2,
                               font=dict(
                color=line_color,
                size=10
            ),
                text=text)

    @staticmethod
    def calculate_stats(data: np.ndarray) -> Dict[str, Optional[Union[int, float]]]:
        stats = {'Total Particles': len(data)}
        bases = ['Mean', 'Std Dev', 'Max', 'Min']
        perc = ['P0', 'P10', 'P50', 'P90', 'P100']
        stats.update({title: None for title in bases + perc})
        if len(data) > 0:
            stats['Mean'] = float(data.mean())
            stats['Std Dev'] = float(data.std())
            stats['Max'] = float(data.max())
            stats['Min'] = float(data.min())
            q = list(int(p[1:]) for p in perc)
            for title, value in zip(perc, np.percentile(data, q=q)):
                stats[title] = float(value)
        return stats

    @staticmethod
    def calculate_xbins(data):
        if data.size == 0:
            xbins = dict(start=0, end=1, size=1)
            return xbins
        min_val, max_val = np.min(data), np.max(data)
        range_span = max(1, (max_val - min_val) / 20)
        power = np.floor(np.log10(range_span))
        bin_width = 10**power

        start = np.floor(min_val / bin_width) * bin_width
        num_bins = int(np.ceil((max_val - start) / bin_width) + 1)
        xbins = dict(start=start, end=start + num_bins * bin_width, size=bin_width)
        return xbins
