"""
PDF export engine for candidate profiles.
Generates a formatted, printable PDF report from a fused canonical candidate profile.
"""
import os
import sys
from typing import Dict, Any, Optional
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export_candidate_to_pdf(candidate: Dict[str, Any], output_path: str) -> str:
    """
    Exports a fused candidate canonical profile to a formatted PDF report.
    Returns the absolute path to the saved file.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, KeepTogether
    )
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT

    # ── Page Setup ─────────────────────────────────────────────────────────────
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    # ── Color Palette ──────────────────────────────────────────────────────────
    INDIGO       = colors.HexColor("#4f46e5")
    INDIGO_LIGHT = colors.HexColor("#818cf8")
    SLATE_BG     = colors.HexColor("#1e293b")
    SLATE_BORDER = colors.HexColor("#334155")
    EMERALD      = colors.HexColor("#10b981")
    TEXT_BODY    = colors.HexColor("#1e293b")
    TEXT_MUTED   = colors.HexColor("#64748b")
    WHITE        = colors.white

    # ── Styles ─────────────────────────────────────────────────────────────────
    base = getSampleStyleSheet()

    def style(name, **kwargs):
        return ParagraphStyle(name, **{"fontName": "Helvetica", "textColor": TEXT_BODY, **kwargs})

    s_name      = style("Name",      fontSize=22, leading=26, textColor=INDIGO, fontName="Helvetica-Bold", spaceAfter=2)
    s_headline  = style("Headline",  fontSize=11, leading=14, textColor=TEXT_MUTED, spaceAfter=6)
    s_section   = style("Section",   fontSize=10, leading=13, textColor=WHITE,
                        fontName="Helvetica-Bold", spaceAfter=2, spaceBefore=4)
    s_body      = style("Body",      fontSize=9,  leading=13, spaceAfter=3)
    s_muted     = style("Muted",     fontSize=8,  leading=12, textColor=TEXT_MUTED)
    s_badge     = style("Badge",     fontSize=8,  leading=11, textColor=INDIGO_LIGHT,
                        fontName="Helvetica-Bold")
    s_label     = style("Label",     fontSize=8,  leading=11, textColor=TEXT_MUTED,
                        fontName="Helvetica-Bold")
    s_meta      = style("Meta",      fontSize=8,  leading=11, textColor=TEXT_MUTED,
                        alignment=TA_RIGHT)
    s_table_hdr = style("TblHdr",    fontSize=8,  leading=11, textColor=WHITE,
                        fontName="Helvetica-Bold")
    s_table_cel = style("TblCel",    fontSize=8,  leading=11)
    s_center    = style("Center",    fontSize=9,  leading=12, alignment=TA_CENTER,
                        textColor=TEXT_MUTED)

    # ── Helper functions ────────────────────────────────────────────────────────
    def section_header(title: str):
        """Coloured section banner."""
        tbl = Table([[Paragraph(title.upper(), s_section)]], colWidths=["100%"])
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), INDIGO),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ]))
        return tbl

    def confidence_bar(ratio: float, width_pts: float = 120) -> Table:
        """Horizontal confidence gauge rendered as a two-cell table."""
        filled = int(ratio * 10)
        gauge_str = "█" * filled + "░" * (10 - filled)
        label = f" {ratio * 100:.1f}%"
        tbl = Table([[Paragraph(f'<font color="#4f46e5">{gauge_str}</font>{label}', s_badge)]],
                    colWidths=[width_pts])
        tbl.setStyle(TableStyle([
            ("LEFTPADDING",   (0, 0), (-1, -1), 0),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 0),
            ("TOPPADDING",    (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        return tbl

    def kv(label: str, value: Optional[str]) -> list:
        """Simple labelled key-value row."""
        v = value if value else "—"
        return [Paragraph(label, s_label), Paragraph(str(v), s_body)]

    # ── Build story ─────────────────────────────────────────────────────────────
    story = []

    # ─── Header: Name + Confidence ────────────────────────────────────────────
    name      = candidate.get("full_name") or "Unnamed Candidate"
    headline  = candidate.get("headline") or ""
    conf      = candidate.get("overall_confidence", 0.0)
    cid       = candidate.get("candidate_id", "")
    gen_date  = datetime.now().strftime("%B %d, %Y %H:%M")

    header_data = [
        [
            Paragraph(name, s_name),
            Paragraph(f"Generated: {gen_date}", s_meta)
        ]
    ]
    header_tbl = Table(header_data, colWidths=["70%", "30%"])
    header_tbl.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "BOTTOM"),
        ("TOPPADDING",    (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(header_tbl)

    if headline:
        story.append(Paragraph(headline, s_headline))

    # Trust meter
    story.append(Paragraph("Ingestion Trust Rating", s_label))
    story.append(confidence_bar(conf))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1, color=INDIGO_LIGHT, spaceAfter=8))

    # ─── Contact Info ──────────────────────────────────────────────────────────
    emails  = ", ".join(candidate.get("emails", [])) or "—"
    phones  = ", ".join(candidate.get("phones", [])) or "—"
    loc     = candidate.get("location") or {}
    loc_str = ", ".join(filter(None, [loc.get("city"), loc.get("region"), loc.get("country")])) or "—"
    yoe     = candidate.get("years_experience")
    links   = candidate.get("links") or {}

    contact_rows = [
        [kv("📧  Emails", emails),   kv("📞  Phones", phones)],
        [kv("📍  Location", loc_str), kv("⏳  Years Experience", str(yoe) if yoe is not None else "—")],
        [kv("🔗  LinkedIn", links.get("linkedin")), kv("🐙  GitHub", links.get("github"))],
    ]

    for row_pair in contact_rows:
        tbl = Table([row_pair], colWidths=["50%", "50%"])
        tbl.setStyle(TableStyle([
            ("VALIGN",        (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING",    (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(tbl)

    story.append(Spacer(1, 6))

    # ─── Skills ────────────────────────────────────────────────────────────────
    skills = candidate.get("skills") or []
    if skills:
        story.append(section_header("Skills Inventory"))
        story.append(Spacer(1, 4))

        skill_header_row = [
            [Paragraph(h, s_table_hdr) for h in ["Skill", "Confidence", "Sources"]]
        ]
        skill_rows = []
        for sk in skills:
            conf_pct = f"{sk.get('confidence', 0) * 100:.0f}%"
            sources  = ", ".join(sk.get("sources", []))
            skill_rows.append([
                Paragraph(sk.get("name", ""), s_table_cel),
                Paragraph(conf_pct, s_table_cel),
                Paragraph(sources, s_table_cel),
            ])

        skill_tbl = Table(
            skill_header_row + skill_rows,
            colWidths=["35%", "15%", "50%"]
        )
        skill_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  SLATE_BG),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID",          (0, 0), (-1, -1), 0.5, SLATE_BORDER),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ]))
        story.append(skill_tbl)
        story.append(Spacer(1, 8))

    # ─── Experience ────────────────────────────────────────────────────────────
    experience = candidate.get("experience") or []
    if experience:
        story.append(section_header("Experience Timeline"))
        story.append(Spacer(1, 4))
        for exp in experience:
            period = f"{exp.get('start', '?')} → {exp.get('end') or 'Present'}"
            title_company = f"<b>{exp.get('title', 'Employee')}</b>  at  <b>{exp.get('company', 'Unknown')}</b>"
            items = [
                [Paragraph(title_company, s_body), Paragraph(period, s_muted)]
            ]
            exp_hdr = Table(items, colWidths=["70%", "30%"])
            exp_hdr.setStyle(TableStyle([
                ("VALIGN",        (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING",    (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]))
            summary = exp.get("summary") or ""
            block = KeepTogether([
                exp_hdr,
                Paragraph(summary, s_muted) if summary else Spacer(1, 1),
                HRFlowable(width="100%", thickness=0.5, color=SLATE_BORDER, spaceBefore=4, spaceAfter=4),
            ])
            story.append(block)

        story.append(Spacer(1, 4))

    # ─── Education ─────────────────────────────────────────────────────────────
    education = candidate.get("education") or []
    if education:
        story.append(section_header("Education"))
        story.append(Spacer(1, 4))
        for edu in education:
            deg_field = f"<b>{edu.get('degree') or 'Degree'}</b> in {edu.get('field') or '—'}"
            inst      = edu.get("institution") or "Unknown"
            end_year  = str(edu.get("end_year")) if edu.get("end_year") else "—"
            story.append(Paragraph(f"{deg_field}  ·  {inst}  ·  Graduated {end_year}", s_body))
            story.append(Spacer(1, 3))

        story.append(Spacer(1, 4))

    # ─── Provenance ────────────────────────────────────────────────────────────
    provenance = candidate.get("provenance") or []
    if provenance:
        story.append(section_header("Data Provenance Traceability"))
        story.append(Spacer(1, 4))

        prov_header = [[Paragraph(h, s_table_hdr) for h in ["Field", "Source File", "Method"]]]
        prov_rows   = []
        seen = set()
        for p in provenance:
            key = (p.get("field"), p.get("source"))
            if key in seen:
                continue
            seen.add(key)
            prov_rows.append([
                Paragraph(p.get("field", ""), s_table_cel),
                Paragraph(p.get("source", ""), s_table_cel),
                Paragraph(p.get("method", ""), s_table_cel),
            ])

        prov_tbl = Table(prov_header + prov_rows, colWidths=["30%", "40%", "30%"])
        prov_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  SLATE_BG),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  WHITE),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("GRID",          (0, 0), (-1, -1), 0.5, SLATE_BORDER),
            ("TOPPADDING",    (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ]))
        story.append(prov_tbl)
        story.append(Spacer(1, 4))

    # ─── Footer ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=1, color=INDIGO_LIGHT, spaceBefore=10, spaceAfter=4))
    story.append(Paragraph(
        f"Candidate ID: {cid}  ·  Generated by EightFold Candidate Data Transformer  ·  {gen_date}",
        s_center
    ))

    doc.build(story)
    return os.path.abspath(output_path)


def export_all_candidates_to_pdf(candidates: list, output_dir: str = ".") -> list:
    """Export every candidate in the list to individual PDF files."""
    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for cand in candidates:
        name = (cand.get("full_name") or "candidate").replace(" ", "_").lower()
        cid  = cand.get("candidate_id", "unknown")[:8]
        file_name = f"{name}_{cid}.pdf"
        out_path  = os.path.join(output_dir, file_name)
        export_candidate_to_pdf(cand, out_path)
        paths.append(out_path)
    return paths
