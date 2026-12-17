---
name: H3 Editor
description: A timeline video editor for MiniMax H3 inside ComfyUI. Two surfaces, two systems - the project site (docs/) and the browser editor (editor/).
colors:
  ground: "#09090b"
  lift: "#111114"
  raised: "#18181c"
  hover: "#222228"
  field: "#0c0c0f"
  window-ground: "#121216"
  window-panel: "#16161a"
  line: "rgba(255, 255, 255, 0.08)"
  line-strong: "rgba(255, 255, 255, 0.14)"
  text: "#f3f1ec"
  muted: "#a3a3ab"
  faint: "#85858e"
  tungsten: "#e0a24a"
  tungsten-hi: "#ecb563"
  tungsten-ink: "#1f1a10"
  live: "#57bdb0"
  screen: "#000000"
  editor-room: "#1b1e23"
  editor-panel: "#22262c"
  editor-raised: "#2d3239"
  editor-hover: "#363c44"
  editor-line: "#3b424b"
  editor-line-hi: "#4b535d"
  editor-text: "#ece8df"
  editor-muted: "#a9b0b8"
  editor-tungsten-hi: "#e8b062"
  editor-live-wash: "#233430"
  editor-danger: "#e58a7a"
typography:
  display:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "clamp(40px, 6vw, 84px)"
    fontWeight: 600
    lineHeight: 0.98
    letterSpacing: "-0.035em"
  headline:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "clamp(34px, 4.4vw, 60px)"
    fontWeight: 600
    lineHeight: 1.02
    letterSpacing: "-0.03em"
  title:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "24px"
    fontWeight: 600
    letterSpacing: "-0.015em"
  title-md:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "22px"
    fontWeight: 600
    lineHeight: 1.2
    letterSpacing: "-0.015em"
  title-sm:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "17px"
    fontWeight: 600
    letterSpacing: "-0.005em"
  lede:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "clamp(17px, 1.4vw, 20px)"
    fontWeight: 400
    lineHeight: 1.5
  body:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.6
    fontFeature: "ss01, cv11"
  body-sm:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.6
  caption:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "14px"
    fontWeight: 400
  label:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "13px"
    fontWeight: 400
  tick:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "11px"
    fontWeight: 400
    fontFeature: "tnum"
  step-numeral:
    fontFamily: "Geist, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "56px"
    fontWeight: 600
    lineHeight: 1
    letterSpacing: "-0.04em"
    fontFeature: "tnum"
  mono:
    fontFamily: "Geist Mono, ui-monospace, Cascadia Mono, SF Mono, Consolas, monospace"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.65
  command:
    fontFamily: "Geist Mono, ui-monospace, Cascadia Mono, SF Mono, Consolas, monospace"
    fontSize: "14.5px"
    fontWeight: 400
  editor-body:
    fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "13px"
    fontWeight: 400
    lineHeight: 1.45
  editor-title:
    fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "15px"
    fontWeight: 600
  editor-label:
    fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif"
    fontSize: "12px"
    fontWeight: 400
rounded:
  tag: "5px"
  block: "6px"
  segment: "7px"
  control: "8px"
  inset: "10px"
  panel: "12px"
  bar: "14px"
  frame: "18px"
  stage: "22px"
  pill: "999px"
  circle: "50%"
  editor-small: "4px"
  editor-control: "6px"
  editor-frame: "8px"
spacing:
  hair: "4px"
  tight: "8px"
  base: "12px"
  pad: "16px"
  row: "22px"
  tile: "28px"
  column: "64px"
  gutter: "clamp(16px, 4vw, 40px)"
  section: "clamp(96px, 12vw, 152px)"
components:
  button-primary:
    backgroundColor: "{colors.tungsten}"
    textColor: "{colors.tungsten-ink}"
    rounded: "{rounded.control}"
    padding: "8px 16px"
    height: "38px"
  button-primary-hover:
    backgroundColor: "{colors.tungsten-hi}"
  button-quiet:
    backgroundColor: "{colors.raised}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "8px 16px"
    height: "38px"
  button-quiet-hover:
    backgroundColor: "{colors.hover}"
  nav-bar:
    backgroundColor: "{colors.lift}"
    rounded: "{rounded.bar}"
    padding: "8px 8px 8px 14px"
  nav-link:
    textColor: "{colors.muted}"
    rounded: "{rounded.control}"
    padding: "7px 12px"
  nav-link-hover:
    backgroundColor: "{colors.raised}"
    textColor: "{colors.text}"
  command-line:
    backgroundColor: "{colors.field}"
    typography: "{typography.command}"
    rounded: "{rounded.inset}"
    padding: "6px 6px 6px 16px"
  segment-track:
    backgroundColor: "{colors.field}"
    rounded: "{rounded.inset}"
    padding: "4px"
  segment-selected:
    backgroundColor: "{colors.tungsten}"
    textColor: "{colors.tungsten-ink}"
    rounded: "{rounded.segment}"
    height: "34px"
  field:
    backgroundColor: "{colors.field}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "9px 11px"
    height: "40px"
  terminal:
    backgroundColor: "{colors.field}"
    textColor: "{colors.text}"
    typography: "{typography.mono}"
    rounded: "{rounded.inset}"
    padding: "14px 16px"
  tile:
    backgroundColor: "{colors.lift}"
    rounded: "{rounded.frame}"
    padding: "28px 28px 24px"
  media-frame:
    backgroundColor: "{colors.screen}"
    rounded: "{rounded.stage}"
  film-play:
    textColor: "{colors.text}"
    rounded: "{rounded.pill}"
    padding: "14px 22px 14px 18px"
  timeline-block:
    backgroundColor: "{colors.raised}"
    rounded: "{rounded.block}"
  editor-button:
    backgroundColor: "{colors.editor-raised}"
    textColor: "{colors.editor-text}"
    rounded: "{rounded.editor-control}"
    padding: "6px 12px"
  editor-field:
    backgroundColor: "{colors.editor-room}"
    textColor: "{colors.editor-text}"
    typography: "{typography.editor-body}"
    rounded: "{rounded.editor-control}"
    padding: "5px 9px"
---

# Design System: H3 Editor

## Overview

**Creative North Star: "The Work Under the Lamp"**

This file governs two surfaces with two separate systems. **The site** (`docs/index.html`, `docs/site.css`, `docs/site.js`) is the project's public page; its tokens are the unprefixed ones above. **The editor** (`editor/`, `editor/editor.css`) is the product's own browser interface; its tokens carry the `editor-` prefix. The two systems share three values by name and hex (tungsten, tungsten ink, live teal) and nothing else. Do not copy tokens from one stylesheet to the other: the site no longer mirrors the editor.

The site plays the category standard at the craft of Runway and Raycast: real renders and the real editor carry every section, set on a near-black neutral ground with lifted surfaces on hairline white-alpha seams. Product footage sits in large rounded media frames; the editor appears as a live app window with a warm tungsten glow rising behind it, the one lamp in a dark room. Type is Geist, tightly tracked at display sizes, with Geist Mono only for commands and code. The page has one authored entrance (the hero frame opening from a band of the picture) and otherwise moves only in response to the visitor.

The editor is a working tool, "The Cutting Room": a cool blue-grey charcoal ladder of flat panels on 1px seams, the operating system's UI face at 13px, small 6px corners, and the same tungsten for action and selection. It is documented here as it stands in `editor/editor.css`; the site redesign of 2026-11-15 did not change it.

**Key Characteristics:**
- Site: near-black neutral ground, three lifted surface steps, hairline white-alpha seams drawn as inset rings.
- Site: one warm accent (tungsten) for the primary action, every selection and the lamplight under framed product UI; live teal only for sound and success.
- Site: Geist self-hosted, 600 weight with negative tracking at display sizes; Geist Mono only in commands and code.
- Site: large radii on media (14 to 22px), 8px on controls; soft, wide, negative-spread shadows only.
- Site: real renders and the real editor UI as the content of every section; no film-prop metaphors.
- Editor: flat charcoal ladder, system UI type, 6px controls, shadows only on what floats over the work.

## Colors

The site is a neutral near-black with warm off-white text and one amber lamp; the editor is a cool blue-grey charcoal with the same lamp.

### Primary
- **Tungsten** (`tungsten`, both surfaces): the lamp. Site: the primary Install button, the selected segment of the pane switch, the ring on the selected render thumbnail, the selected timeline block's border, the playhead and its head, the focus ring, the play icon on the launch film button, numbers in terminal output, the selection highlight (at 32% alpha), and the warm glow behind the editor window and the full editor screenshot. Its text partner is **Tungsten Ink** (`tungsten-ink`), used only on tungsten fills.
- **Tungsten Lit** (`tungsten-hi`, site): hover of tungsten fills. The editor has its own, slightly different hover tone (`editor-tungsten-hi`).

### Secondary
- **Live Teal** (`live`, both surfaces): sound and success. Site: the sound waveform (0.8 opacity over a 6% teal wash of the sound lane), the terminal prompt, and the Copy button once it has copied. Editor: the render queue, progress and the live preview badge, with `editor-live-wash` as its muted ground.

### Neutral (site)
- **Ground** (`ground`): the page, and the dark end of every scrim over video.
- **Lift** (`lift`): the first surface up: the floating nav bar (at 72% alpha with blur), the showcase panel, bento tiles, the close panel, table heads, the big agent terminal.
- **Raised** (`raised`): quiet buttons, the Copy button, the nav menu, timeline blocks, hover of nav links and tools.
- **Hover** (`hover`): hover of anything already on raised; the open menu summary.
- **Field** (`field`): the inset ground of fields, terminals, the command line and the segment track, so an input reads as a hole cut below its surface.
- **Window Ground and Window Panel** (`window-ground`, `window-panel`): the two surfaces inside the editor window (stage, then side pane, track heads and ruler). They are written as raw hex in `site.css`, not custom properties.
- **Line and Line Strong** (`line`, `line-strong`): white-alpha hairlines. Line for every seam, row rule and table rule; Line Strong for the outer edge of things that hold product UI (the window, the full screenshot, the film, the command line, the menu).
- **Text** (`text`): warm off-white for headings, body and values.
- **Muted** (`muted`): section intros, paragraphs, nav links, field labels, table cells.
- **Faint** (`faint`): credits, ruler ticks, fact terms, table heads, step numerals, list markers, the footer.
- **Screen** (`screen`): pure black behind video only.

### Neutral (editor)
- **Room, Panel, Raised, Hover** (`editor-room` to `editor-hover`): the editor's surface ladder, from app ground up to the hover of raised controls.
- **Line and Line Hi** (`editor-line`, `editor-line-hi`): seams, borders and scrollbar thumbs; Line Hi for emphasized edges.
- **Text and Muted** (`editor-text`, `editor-muted`): values and labels.
- **Danger** (`editor-danger`): error notices only.

### Named Rules
**The One Lamp Rule.** Tungsten marks action, selection and the light under the product, never decoration. A region has one tungsten button; everything else in it is quiet. Selection, playhead and focus are tungsten because they are the same "this one" signal. Applies to both surfaces.

**The Sound-or-Done Rule.** Live teal means sound, running or done. Never use it for links, headings or a second brand color. Applies to both surfaces.

**The Two Ladders Rule.** Each surface steps its own ladder: the site ground, lift, raised, hover with field dropping below; the editor room, panel, raised, hover. A thing hovers one step up its own ladder. Never mix rungs across the two systems.

## Typography

**Display Font (site):** Geist, self-hosted variable woff2 (with ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif)
**Body Font (site):** Geist, with stylistic sets `ss01` and `cv11` on
**Label/Mono Font (site):** Geist Mono (with ui-monospace, Cascadia Mono, SF Mono, Consolas), ligatures off
**Editor Font:** the system UI stack (system-ui, -apple-system, Segoe UI, sans-serif); no webfont and no mono stack

**Character:** On the site, Geist at 600 with tight negative tracking gives the confident, engineered headline voice of current product sites, while body text stays untracked and open at 1.6. The editor uses the operating system's face, so it reads as part of the user's machine.

### Hierarchy (site)
- **Display** (600, clamp 40 to 84px, 0.98, -0.035em, balanced wrap): the one hero headline, over video. The close panel's headline is a near sibling (clamp 36 to 68px, 1, -0.035em).
- **Headline** (600, clamp 34 to 60px, 1.02, -0.03em, balanced wrap): section headings, left column of each section head.
- **Title** (600, 24px, -0.015em): install step headings.
- **Title Medium** (600, 22px, 1.2, -0.015em): bento tile headings.
- **Title Small** (600, 17px, -0.005em): feature row headings; the inspector's shot name is 18px.
- **Lede** (400, clamp 17 to 20px, 1.5, max 56ch): the line under the hero headline. Section intros are 17px/1.6 in muted, max 60ch.
- **Body** (400, 16px, 1.6): reading text, 58 to 72ch.
- **Body Small** (400, 15 to 15.5px, 1.6): tile and row paragraphs, buttons.
- **Caption** (14px): credits, notes, footer, table cells, the Copy button.
- **Label** (13 to 13.5px, muted or faint, sentence case): field labels, track heads, the showcase's "What was written", facts.
- **Tick** (11px, tabular): ruler numbers only.
- **Step Numeral** (600, 56px, -0.04em, tabular, faint; 40px under 860px): the install step counters.
- **Mono** (13px/1.65; 13.5px in the big terminal): terminal blocks; inline code at 0.9em. **Command** (14.5px; 13px under 640px): the install command line.

### Hierarchy (editor)
- **Editor Body** (13px/1.45): the base of every panel and control. **Editor Title** (600, 15px): panel and shot names. **Editor Label** (12px, muted): hints, meta and tips. The clock is 20px.

### Named Rules
**The Tight Display Rule.** Site headings at 22px and up are weight 600 with negative tracking (-0.015em to -0.04em) that grows with size; body and labels are never tracked.

**The Tabular Time Rule.** Every timecode, duration, count, step number and model size uses tabular numerals. Applies to both surfaces.

**The Sentence-Case Label Rule.** Labels are small, muted and in sentence case. No uppercase, no letter-spaced labels, on either surface.

**The Mono Means Code Rule.** Geist Mono appears only in commands, terminals and inline code. Never for labels, numbers or decoration.

## Layout

**Site.** Content sits in a centered wrap of max 1240px inside a fluid gutter (`gutter`). The nav is a floating rounded bar, sticky 12px from the top and inset by the gutter; anchors offset 96px for it. The hero is a full-width rounded media frame up to 1480px wide, `calc(100svh - 96px)` tall within 560 to 900px, with the copy block anchored bottom-left (max 760px) over a bottom and left scrim, and a credit and sound toggle along the bottom edge.

Sections are separated by vertical space (`section`), never by color bands. Each opens with a two-column head (headline left, muted intro right, aligned to the bottom; stacked under 1080px). The showcase is a panel holding a stage (1.75fr) beside the prompt text (min 300px), with five render picks in a row beneath. The editor window is stage plus a side pane of clamp(300px, 30%, 380px) over a full-width timeline. Features are a full screenshot, then a three-column bento (one wide tile, two tall), then a two-column list of ruled rows (22px vertical padding, 64px column gap). Install steps are ruled rows indented 120px for the numeral. Grid gaps are 16px between panels, 12px inside; tiles pad 28px.

Breakpoints: 1080px (heads and showcase stack, bento to two columns, agents stack), 860px (nav links fold into a menu, the window stacks stage, timeline, side; rows go single column; steps put the numeral above), 640px (bento single column, picks scroll sideways at 120px, track heads hide and lanes shrink, tables become label and value cards, the GitHub button drops to its icon).

**Editor.** A full-viewport app: a 104px head, a resizable side bin, viewer and inspector, and a timeline of clamp(230px, 34vh, 380px). Panels meet at seams; insets are 12 to 16px; controls are about 30px tall.

## Elevation & Depth

**Site.** A hybrid: tonal lift plus hairline inset rings carry structure; soft shadows are reserved for things that float (the nav bar, the menu, glass controls over video) and for the framed product UI, which also gets a warm glow from below the top edge. All drop shadows are wide, low and negative-spread, never a hard offset. Glass appears only on things over video or over the page while scrolling: the nav bar (blur 16px, saturate 140%), the round sound toggles (blur 10px) and the launch film's play button (blur 12px).

### Shadow Vocabulary (site)
- **Seam** (`box-shadow: 0 0 0 1px var(--line) inset`): the edge of every panel, tile, field, button and thumbnail. Structure, not elevation.
- **Primary lift** (`box-shadow: 0 1px 0 rgba(255,255,255,0.25) inset, 0 6px 18px -8px rgba(224,162,74,0.6)`): the tungsten button only.
- **Float** (`box-shadow: 0 0 0 1px var(--line) inset, 0 12px 32px -12px rgba(0,0,0,0.6)`): the sticky nav bar.
- **Menu** (`box-shadow: 0 0 0 1px var(--line-strong) inset, 0 18px 40px -12px rgba(0,0,0,0.8)`): the folded nav menu.
- **Glass control** (`box-shadow: 0 0 0 1px rgba(255,255,255,0.18) inset, 0 12px 30px -10px rgba(0,0,0,0.7)`): the film play button.
- **Window lamp** (`box-shadow: 0 0 0 1px var(--line-strong) inset, 0 40px 80px -30px rgba(0,0,0,0.8), 0 -20px 80px -40px rgba(224,162,74,0.35)`, plus a blurred radial tungsten glow at 22% behind the top edge): the live editor window.
- **Screenshot lamp** (`box-shadow: 0 0 0 1px var(--line-strong), 0 40px 90px -40px rgba(0,0,0,0.9), 0 -30px 90px -50px rgba(224,162,74,0.4)`): the full editor screenshot.

### Shadow Vocabulary (editor)
- **Dialog** (`box-shadow: 0 18px 50px rgba(0, 0, 0, 0.45)`): the keyboard dialog.
- **Note box** (`box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45)`): the frame note editor over the viewer.
- **Toast** (`box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35)`): toasts, menus and tips.

### Named Rules
**The Lamp Under the Product Rule.** Only framed product UI (the editor window, the editor screenshot) gets the warm tungsten glow. Text panels, tiles and media get a seam and at most a neutral drop.

**The Seam Rule.** On both surfaces, things that lie on the page meet at a 1px line; only things that float over the work get a shadow. The site draws its seams as inset rings, the editor as borders.

## Shapes

**Site.** Corners grow with what they hold. Controls are 8px (buttons, nav links, fields, tools, menu items); the segment track is 10px with 7px segments; the command line and terminals 10px; render thumbnails 10px; menus and tables 12px; the nav bar, showcase stage, editor screenshot and big terminal 14px; the editor window, bento tiles and the film 18px; the hero frame, showcase panel and close panel 22px (the hero drops to 18px under 640px). Inside the editor window, timeline blocks are 6px with 5px name tags and the viewer screen 8px. Pills (999px) for the film play button; circles for the round sound toggles. Screenshots inside tiles bleed off the bottom-right edge with a 12px top-left corner. The playhead head is a clipped pentagon. Icons are inline SVG, 18px, 1.75 round stroke; solid fills only for play, pause and the GitHub mark.

**The Step-Down Corner Rule.** A child's corner is always smaller than its container's: 22 holds 14, 18 holds 17 holds 8, 18 holds 12.

**Editor.** Small, steady corners: 6px controls and fields, 8px dialogs, menus and note boxes, 4px thumbnails and tags, 3px project shots, pills (12px and 20px) for start chips and cast picks, circles for status dots and avatars.

## Components

### Buttons (site)
Crisp, compact and quick.
- **Shape:** 8px corners, min height 38px (36px in the nav bar), 8px 16px padding, 8px icon gap, 15px at weight 500.
- **Primary:** tungsten fill, tungsten ink at 600, primary lift shadow; hovers to Tungsten Lit. One per region.
- **Quiet:** raised fill with a seam; hovers to hover. The default for everything else (GitHub, menu, close links).
- **Round:** 40px circle of ground at 55% with a 16% white ring and blur, for sound toggles over video; hovers to 80%.
- **Tool:** transparent, muted icon, 38 by 36px; hovers to raised with text. The play tool is 48px wide on raised.
- **Hover / Focus:** background and color transition 0.15s ease-out (0.12s on tools and segments), removed under reduced motion. Focus is a 2px tungsten outline at 2px offset with 6px corners.

### Navigation (site)
- **Bar:** a floating, sticky, 14px-rounded bar of lift at 72% alpha with blur, the float shadow, and inside it the wordmark (28px icon at 7px corners, 600 at 16px), muted section links, a spacer, a quiet GitHub button and the primary Install.
- **Links:** muted, 14.5px, 7px 12px padding, 8px corners; hover to text on raised. Under 860px they fold into a quiet menu button that opens a 12px raised list with the menu shadow.
- **Inline links:** inherit color with a 1px underline at 35% text, offset 3px; the underline turns full text on hover.

### Command Line (site)
- A field box at 82% alpha, 10px corners, Line Strong ring, holding the mono command (scrolling sideways with no visible scrollbar) and a Copy button inset on the right that turns live teal when done. Under 640px the Copy label hides to its icon.

### Cards / Containers (site)
- **Panels and tiles:** lift fill, seam ring, 18 to 22px corners, 16px padding for panels, 28px for tile text. Bento tiles pair a heading and muted paragraph with a real UI capture bleeding off the edge.
- **Ruled rows:** feature rows and install steps are not cards: a 1px line above each, generous vertical padding.
- **Tables:** 12px seam-ringed box, lift header in faint at 500, line rules, right-aligned tabular numbers; label and value cards under 640px.

### Inputs / Fields (site, inside the editor window)
- **Style:** label above in muted 13px, value in a field-colored 8px box with a seam, 9px 11px padding, 14px text, min height 40px; empty values turn muted. Pairs sit two-up and stack at 640px.
- **Segment switch:** a field track with a seam and 4px padding, equal 7px segments; selected is tungsten fill with tungsten ink at 600. Switching panes plays a 0.22s opacity rise.

### Showcase (site, signature)
The words and the render, swapped together. A stage plays the chosen render; beside it, the label "What was written", the prompt and the facts (terms faint, values muted and tabular). Below, five 16:9 picks at 55% opacity (85% on hover) with captions; the selected pick is full opacity with a 2px tungsten ring. Choosing one fades the clip out over 0.35s and brings the prompt in word by word (opacity and a 4px blur, 0.5s).

### Editor Window (site, signature)
The kitchen cut as the editor holds it, rebuilt as a live, draggable demo: viewer with a black 8px screen, a transport row of tools and a tabular clock, a side pane of shot fields or agent terminals, and a timeline of track heads, ruler, picture lane with filmstrip blocks and a sound lane with a teal waveform, under a 2px tungsten playhead. The whole window sits under the window lamp. The scrolling pane fades out over its last 36px.

### Hero (site, signature)
A full-width rounded frame playing the cut muted, with a bottom and left scrim, the headline, lede, command line and a quiet alternative line bottom-left. Its one authored moment: on load, the frame opens from a band of the picture (clip-path from 18% 6% inset, brightness 0.6 to 1, 1.3s) and the copy and foot rise in after it (14px, 6px blur, 1s, at 0.35s and 0.55s). Removed under reduced motion.

### Terminal (site)
- Field box with a seam, 10px corners, mono 13px/1.65, wrapped lines with hanging indent. Prompt live teal, output and keys muted, strings text, numbers tungsten. The large agents terminal is on lift with 14px corners and 22px 24px padding.

### Editor controls (editor)
- **Buttons:** 6px corners, 6px 12px padding, background transition 0.12s; tungsten fill for the primary action, raised for the rest.
- **Fields and selects:** room ground, 1px line border, 6px corners, 5px 9px padding at 13px; selects carry a drawn chevron.
- **Tools:** icon-only, transparent and muted, hovering to raised; a `data-tip` tooltip on hover-colored ground with the toast shadow.
- **Tabs:** muted 13px labels; the selected tab is text at 600 with a 2px tungsten rule under it.
- **Menus and dialogs:** panel with a seam, 8px corners, the toast or dialog shadow; they fade in over 0.16s rising 6px.
- **Timeline:** raised blocks, the selected one with a tungsten border; tungsten playhead; tungsten note marks on the ruler.

## Do's and Don'ts

### Do:
- **Do** say which surface a new rule is for: site tokens in `docs/site.css`, editor tokens in `editor/editor.css`, and never copy one into the other.
- **Do** keep one tungsten action per region and make every selection, playhead and focus ring tungsten, on both surfaces.
- **Do** let real renders and real editor UI carry each site section, in rounded media frames that step their corners down inside.
- **Do** draw site seams as 1px white-alpha inset rings (`line`), with `line-strong` on the edge of anything that frames product UI.
- **Do** keep the warm glow for framed product UI only, and keep site drop shadows wide, soft and negative-spread.
- **Do** set site headings in Geist 600 with negative tracking, body untracked at 1.6, and Geist Mono only for commands and code.
- **Do** use tabular numerals for every time, count, size and step number.
- **Do** draw icons as inline SVG at 18px with a 1.75 round stroke.
- **Do** keep motion to the hero's one entrance and responses to the visitor, and remove it all under reduced motion.

### Don't:
- **Don't** dress the site in film-prop metaphors (test cards, scripts, darkrooms, contact sheets); the real timeline, transport and viewer are product, not props.
- **Don't** use tungsten or teal as decoration, large background fills, headings or link color.
- **Don't** add a light theme or a second accent hue on either surface.
- **Don't** use uppercase or letter-spaced labels, or small headings above section titles.
- **Don't** use hard offset shadows or colored drop shadows other than the tungsten primary lift and the lamp glows.
- **Don't** put Geist or any webfont into the editor; the editor's face is the system UI stack.
- **Don't** give the editor the site's large radii; editor corners stay at 3 to 8px, with pills only for chips and cast picks.
