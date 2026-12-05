from collections import defaultdict, namedtuple

import svgwrite
from IPython.display import SVG

RELATIONS = {
    "root": "корень", "dep": "прочая связь", "punct": "пунктуация", "nsubj": "подлежащее",
    "nsubjpass": "подлеж. пассива", "csubj": "придат. подлежащее", "csubjpass": "придат. в пассиве",
    "dobj": "прямое доп.", "dative": "косвенное доп.", "ccomp": "придат. дополнение",
    "xcomp": "открытое доп.", "acomp": "признак при глаголе", "attr": "именная часть",
    "oprd": "признак объекта", "agent": "деятель в пассиве", "advcl": "обстоят. придаточное",
    "advmod": "наречное опред.", "npadvmod": "именная группа", "amod": "определение",
    "acl": "придат. при имени", "relcl": "относит. придаточное", "nmod": "именное определение",
    "poss": "принадлежность", "appos": "приложение", "nummod": "количество",
    "quantmod": "уточнение количества", "det": "определитель", "predet": "предопределитель",
    "case": "показатель падежа", "prep": "предлог", "pobj": "доп. предлога",
    "pcomp": "оборот при предлоге", "mark": "маркер подчинения", "aux": "вспомогат. глагол",
    "auxpass": "показатель пассива", "conj": "однородный член", "cc": "сочинит. союз",
    "preconj": "первая часть союза", "compound": "часть сочетания", "prt": "частица глагола",
    "parataxis": "бессоюзная связь", "expl": "формальный аргумент", "intj": "междометие",
    "neg": "отрицание", "meta": "метапомета",
}


TreeWord = namedtuple("TreeWord", "text id head deprel")


def relation_name(tag):
    return RELATIONS.get(tag.lower(), "прочая связь")


def arc_layout(words):
    sides = {-1: [], 1: []}
    links = sorted((w for w in words if w.head), key=lambda w: abs(w.id - w.head))
    for word in links:
        left, right = sorted((word.head, word.id))
        preferred = -1 if word.head < word.id else 1
        choices = []
        for side, arcs in sides.items():
            crossings = sum(left < a < right < b or a < left < b < right for a, b, _, _ in arcs)
            level = 1 + max((n for a, b, n, _ in arcs if left < b and a < right), default=0)
            choices.append((crossings, level, side != preferred, side))
        _, level, _, side = min(choices)
        sides[side].append((left, right, level, word))
    return sides


def attachment_points(arcs, centers, widths):
    neighbors = defaultdict(list)
    for left, right, _, _ in arcs:
        neighbors[left].append(right)
        neighbors[right].append(left)
    ports = {}
    for node, others in neighbors.items():
        others.sort(key=lambda other: (other > node, -other))
        gap = min(8, (widths[node] - 12) / len(others))
        for i, other in enumerate(others):
            ports[node, other] = centers[node] + (i - (len(others) - 1) / 2) * gap
    return ports


def draw_tree(sentence):
    words = [TreeWord(t.text, t.i - sentence.start + 1,
                      0 if t.head.i == t.i else t.head.i - sentence.start + 1, t.dep_)
             for t in sentence]
    sides = arc_layout(words)
    widths = {w.id: max(52, 9 * len(w.text) + 14) for w in words}
    for word in words:
        if word.head and abs(word.id - word.head) == 1:
            label_width = 8 * len(relation_name(word.deprel)) + 14
            widths[word.id] = max(widths[word.id], label_width)
            widths[word.head] = max(widths[word.head], label_width)

    centers = {}
    width = 0
    for word in words:
        space = widths[word.id] + 8
        centers[word.id] = width + space / 2
        width += space

    heights = {side: 30 * max((level for _, _, level, _ in arcs), default=0) + 20
               for side, arcs in sides.items()}
    row = heights[-1] + 18
    height = row + 18 + heights[1]
    svg = svgwrite.Drawing(size=(width, height), font_family="sans-serif", text_anchor="middle")
    svg.viewbox(0, 0, width, height)
    svg.add(svg.rect(size=("100%", "100%"), fill="white"))
    ink = "#365a78"
    arrow = svg.marker(insert=(6, 3), size=(6, 6), orient="auto")
    arrow.add(svg.path(d="M0,0 L6,3 L0,6 Z", fill=ink))
    svg.defs.add(arrow)

    for side, arcs in sides.items():
        ports = attachment_points(arcs, centers, widths)
        edge = row + side * 18
        for _, _, level, word in arcs:
            start, end = ports[word.head, word.id], ports[word.id, word.head]
            track = edge + side * 30 * level
            turn = 6 if start < end else -6
            path = (f"M {start},{edge} V {track - side * 6} Q {start},{track} {start + turn},{track} "
                    f"H {end - turn} Q {end},{track} {end},{track - side * 6} V {edge}")
            arc = svg.path(d=path, fill="none", stroke=ink, stroke_width=1.5, marker_end=arrow.get_funciri())
            label = relation_name(word.deprel)
            arc.set_desc(title=f"{words[word.head - 1].text} → {word.text} · {label} ({word.deprel})")
            svg.add(arc)
            label_y = track - 4 if side == -1 else track + 13
            svg.add(svg.text(label, insert=((start + end) / 2, label_y), font_size=12, fill=ink))

    for word in words:
        x, box = centers[word.id], widths[word.id]
        root = word.head == 0
        svg.add(svg.rect(insert=(x - box / 2, row - 18), size=(box, 36), rx=5,
                         fill="#fff3e5" if root else "white", stroke="#ab6636" if root else "#afbeca"))
        svg.add(svg.text(word.text, insert=(x, row if root else row + 5), font_size=16, fill="#192d3b"))
        if root:
            svg.add(svg.text(RELATIONS["root"], insert=(x, row + 13), font_size=10, font_weight="bold", fill="#874720"))
    return SVG(svg.tostring())
