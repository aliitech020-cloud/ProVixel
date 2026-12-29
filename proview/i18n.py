"""Very small English / Arabic translation table."""
from __future__ import annotations

LANG = "en"

_STRINGS = {
    "app_title": ("ProVixel - STL Viewer", "ProVixel - عارض ملفات STL"),
    # menus
    "menu_file": ("&File", "&ملف"),
    "menu_edit": ("&Edit", "&تحرير"),
    "menu_view": ("&View", "&عرض"),
    "menu_tools": ("&Tools", "&أدوات"),
    "menu_help": ("&Help", "&مساعدة"),
    "menu_language": ("Language", "اللغة"),
    "open": ("Open model (STL / PLY)...", "فتح نموذج (STL / PLY)..."),
    "save": ("Save model as...", "حفظ النموذج باسم..."),
    "save_merged": ("Export visible models merged...", "تصدير النماذج الظاهرة كملف واحد..."),
    "exit": ("Exit", "خروج"),
    "undo": ("Undo", "تراجع"),
    "reset_view": ("Fit all", "ملاءمة الكل"),
    "view_front": ("Front", "أمامي"),
    "view_back": ("Back", "خلفي"),
    "view_left": ("Left", "يسار"),
    "view_right": ("Right", "يمين"),
    "view_top": ("Top", "علوي"),
    "view_bottom": ("Bottom", "سفلي"),
    "view_iso": ("Isometric", "منظور"),
    "scan_colors": ("Show scan colors (PLY)", "إظهار ألوان المسح"),
    "scan_colors_row": ("Show this model's scan colors", "إظهار ألوان هذا النموذج"),
    "toggle_visible": ("Show / hide", "إظهار / إخفاء"),
    "drag_panel": ("Drag to move the panel", "اسحب لتحريك اللوحة"),
    "tool_section": ("Section view", "مقطع"),
    "tile_section": ("Section", "مقطع"),
    "section_title": ("Section view", "عرض المقطع"),
    "section_help": ("Drag a line across the models in the 3D view (left mouse). The models are sliced "
                     "along that line for viewing only - nothing is changed. Right drag still rotates.",
                     "ارسم خطًا عبر النماذج في العرض ثلاثي الأبعاد."),
    "section_offset": ("Move", "تحريك"),
    "section_clip": ("Hide one side", "إخفاء جهة"),
    "section_flip": ("Flip side", "عكس الجهة"),
    "section_clear": ("Clear", "مسح"),
    "section_none": ("No section yet - drag a line in the 3D view.", "لا يوجد مقطع بعد."),
    "section_view_help": ("Click two points to measure (snaps to the curves). Wheel = zoom, right drag = pan, "
                          "double-click = fit. Hover the colored curve to read the gap.",
                          "انقر نقطتين للقياس. العجلة للتكبير، الزر الأيمن للتحريك."),
    "gap_reference": ("Reference", "المرجع"),
    "gap_compared": ("Compared", "المقارن"),
    "gap_limits": ("Gap colors", "ألوان الفرق"),
    "gap_choose": ("Choose a reference and a compared model to see the gap.", "اختر نموذجين لعرض الفرق."),
    "gap_stats": ("Gap along this section:  max {max:.3f} mm  |  mean {mean:.3f} mm",
                  "الفرق في هذا المقطع: الأقصى {max:.3f} مم | المتوسط {mean:.3f} مم"),
    "flat_view": ("Flat (sharp) shading", "عرض حاد"),
    "tile_flat": ("Flat", "حاد"),
    "tool_orient": ("Orientation", "الاتجاه"),
    "tile_orient": ("Orient", "اتجاه"),
    "orient_title": ("Orientation", "تعديل الاتجاه"),
    "orient_help": ("Drag a colored ring to rotate the model around that axis, or an arrow to move it "
                    "(hold Shift for fine steps). Drag elsewhere to turn the camera. The blue plane is "
                    "horizontal (the XY plane) - use it to level the model. Changes are kept when you save.",
                    "اسحب الحلقات للتدوير والأسهم للتحريك."),
    "orient_model": ("Model: {name}", "النموذج: {name}"),
    "orient_plane": ("Show horizontal reference plane", "إظهار المستوي المرجعي"),
    "orient_step": ("Step", "الخطوة"),
    "orient_rotate_axis": ("Rotate {axis}", "تدوير {axis}"),
    "orient_drop": ("Place model on the plane", "وضع النموذج على المستوي"),
    "orient_cancel": ("Cancel changes", "إلغاء التغييرات"),
    "orient_cancel_tip": ("Back to the orientation the model had when you opened this tool",
                          "العودة للاتجاه عند فتح الأداة"),
    "orient_reset": ("Reset to original", "العودة للأصل"),
    "orient_reset_tip": ("Back to the orientation stored in the file (undoes alignment too)",
                         "العودة لاتجاه الملف الأصلي"),
    "material": ("Material", "المادة"),
    "custom_color": ("Custom color...", "لون مخصص..."),
    "hidden_model": ("{name} hidden - show it again with the eye button in the models list.",
                     "تم إخفاء {name}"),
    "tool_builder": ("Model builder", "صنع القالب"),
    "tile_builder": ("Model", "قالب"),
    "builder_title": ("Model builder", "صنع القالب"),
    "builder_help": ("Turns the selected scan(s) into printable models: the scan's open edge is extended "
                     "to a flat base. Optionally hollow (open base so resin can drain, smooth inside) and "
                     "reinforced with a honeycomb. Upper and lower jaws are detected automatically; several "
                     "selected models or separate arches in one file each get their own model. Select the upper and "
                     "lower scan together (Ctrl+click) for parallel bases; drag a blue base plane to make that "
                     "base taller or shorter.",
                     "يحوّل المسح المحدد إلى قالب قابل للطباعة."),
    "builder_base": ("Base height", "ارتفاع القاعدة"),
    "builder_hollow": ("Hollow model (open base)", "قالب مجوّف (قاعدة مفتوحة)"),
    "builder_wall": ("Wall thickness", "سماكة الجدار"),
    "builder_honeycomb": ("Honeycomb inside", "خلايا سداسية في الداخل"),
    "builder_cell": ("Cell size", "حجم الخلية"),
    "builder_rib": ("Rib thickness", "سماكة الضلع"),
    "builder_quality": ("Quality", "الجودة"),
    "quality_fine": ("Fine", "عالية"),
    "quality_normal": ("Normal", "عادية"),
    "quality_fast": ("Fast", "سريعة"),
    "builder_go": ("Create model", "إنشاء القالب"),
    "builder_base_tip": ("Height of the base below the trim level (or the lowest point of the scan). "
                         "Drag the blue base plane in the view to set it for each jaw separately.",
                         "ارتفاع القاعدة. اسحب المستوى الأزرق لكل فك."),
    "builder_live": ("Live preview (updates while you change the settings)", "معاينة مباشرة"),
    "builder_live_tip": ("The model is rebuilt in the background at a faster detail after every change "
                         "and shown in place of the scan. Create model builds it at the chosen quality.",
                         "معاينة القالب أثناء تغيير الإعدادات."),
    "builder_preview_busy": ("Updating the preview...", "جاري تحديث المعاينة..."),
    "builder_preview_ready": ("Preview (faster detail). Press Create model to make it.",
                              "معاينة. اضغط إنشاء القالب."),
    "builder_preview_failed": ("Preview not possible: {err}", "تعذرت المعاينة: {err}"),
    "builder_from_view": ("Set from view", "من زاوية العرض"),
    "builder_from_view_tip": ("Turn the view so you look straight at the teeth, then press: the base is "
                              "made perpendicular to the view direction (flat towards the back of the screen).",
                              "القاعدة عمودية على اتجاه النظر."),
    "builder_dir_view": ("Base: perpendicular to the view", "القاعدة: عمودية على النظر"),
    "builder_dir_auto": ("Base: automatic", "القاعدة: تلقائي"),
    "builder_dir_model": ("Base: model's own Z axis", "القاعدة: محور Z"),
    "text_title": ("Text label", "كتابة نص"),
    "text_text": ("Text", "النص"),
    "text_placeholder": ("e.g. Dr. Ali, 14/11 #23", "مثال: د. علي، 14/11"),
    "text_size": ("Text height", "ارتفاع النص"),
    "text_mode": ("Type", "النوع"),
    "text_engrave": ("Engrave (cut in)", "حفر"),
    "text_emboss": ("Emboss (raised)", "نافر"),
    "text_depth": ("Depth / height", "العمق / الارتفاع"),
    "text_place": ("Place text (click on the model)", "ضع النص (انقر على القالب)"),
    "text_place_tip": ("Move the mouse over the model to see the text; click to put it there. The top "
                       "of the letters points to the top of the screen.", "انقر على القالب لوضع النص."),
    "text_place_status": ("Click on the model where the text should go (the text is upright on screen).",
                          "انقر على مكان النص."),
    "text_help": ("Any characters work: letters, digits, Arabic, commas and other marks. Put the text on "
                  "a smooth, fairly flat area (e.g. the side of the base). Ctrl+Z removes it again.",
                  "أي حروف أو أرقام أو علامات. Ctrl+Z للتراجع."),
    "text_empty": ("Type the text first.", "اكتب النص أولًا."),
    "text_done": ("Text added. Ctrl+Z removes it.", "تمت إضافة النص."),
    "builder_done": ("{n} model(s) created ({faces:,} triangles). The scan is hidden; save a model with "
                     "File > Save model as.", "تم إنشاء {n} قالب ({faces:,} مثلث)."),
    "builder_auto": ("Detect teeth direction automatically (upper / lower)", "اكتشاف اتجاه الأسنان تلقائيًا"),
    "builder_trim": ("Trim the scan edge flat", "قص حافة المسح بشكل مستوٍ"),
    "builder_trim_level": ("Trim level", "مستوى القص"),
    "builder_trim_tip": ("Cuts the scan with a flat plane just above most of its edge, so hanging tissue and "
                         "edges that fold back under the model are removed and the base joins a clean line. "
                         "0 = automatic; a positive value cuts higher (more is removed), negative keeps more.",
                         "يقص المسح بمستوٍ لإزالة الأنسجة المتدلية. 0 = تلقائي."),
    "builder_edge": ("Edge smoothing", "تنعيم الحافة"),
    "builder_inner": ("Inner smoothness", "نعومة الداخل"),
    "repair_title": ("Repair scan", "إصلاح المسح"),
    "repair_max": ("Fill holes up to", "سد الثقوب حتى"),
    "repair_found": ("Holes: {small} will be filled, {big} larger (raise the size to fill them). "
                     "The scan's outer edge is never closed. With a selection (Cut brush) only the hole inside "
                     "it is closed, also an opening like a screw channel in a closed crown.",
                     "ثقوب: {small} ستُسد، {big} أكبر من الحد. مع التحديد تُسد الفتحة داخل التحديد فقط."),
    "repair_go": ("Fill holes", "سد الثقوب"),
    "repair_done": ("{n} hole(s) filled.", "تم سد {n} ثقب."),
    "builder_memory": ("Not enough memory for this quality - choose Normal or Fast.",
                       "الذاكرة غير كافية - اختر جودة أقل."),
    "tool_survey": ("Path of insertion / undercuts", "مسار الإدخال"),
    "tile_survey": ("Undercut", "أندركت"),
    "survey_title": ("Path of insertion", "مسار الإدخال"),
    "survey_help": ("Shows the undercuts for a path of insertion. Turn the model until you look along the "
                    "path you want, then press the button. The arrow shows the insertion direction; coloured "
                    "areas are undercuts, by depth (horizontal distance, like an undercut gauge).",
                    "يعرض الأندركت لمسار الإدخال."),
    "survey_from_view": ("Set path from current view", "تحديد المسار من زاوية النظر"),
    "survey_from_view_tip": ("The path of insertion becomes the direction you are looking in",
                             "مسار الإدخال = اتجاه النظر الحالي"),
    "survey_auto": ("Auto (occlusal)", "تلقائي"),
    "survey_auto_tip": ("Perpendicular to the occlusal plane", "عمودي على المستوى الإطباقي"),
    "survey_look": ("Look along path", "النظر مع المسار"),
    "survey_tilt": ("Tilt", "إمالة"),
    "survey_arrow": ("Show insertion arrow", "إظهار سهم الإدخال"),
    "survey_legend": ("Undercut depth:", "عمق الأندركت:"),
    "survey_stats": ("Deepest undercut: {depth:.2f} mm", "أعمق أندركت: {depth:.2f} مم"),
    "survey_none": ("No undercuts for this path.", "لا يوجد أندركت لهذا المسار."),
    "tile_cut": ("Cut", "قطع"),
    "tile_align": ("Align", "محاذاة"),
    "tile_merge": ("Merge", "دمج"),
    "tile_colors": ("Colors", "ألوان"),
    "tile_edges": ("Edges", "حواف"),
    "tile_fit": ("Fit", "ملاءمة"),
    "wireframe": ("Show edges", "إظهار الحواف"),
    "parallel": ("Parallel view (no perspective)", "إسقاط متعامد"),
    "tool_cut": ("Cut", "قطع"),
    "tool_align": ("Alignment", "محاذاة"),
    "shortcuts": ("Shortcuts", "اختصارات"),
    "about": ("About", "حول"),
    "restart_lang": ("The language will change after restarting the program.", "سيتم تغيير اللغة بعد إعادة تشغيل البرنامج."),
    # model panel
    "models": ("Models", "النماذج"),
    "color": ("Color", "اللون"),
    "opacity": ("Opacity", "الشفافية"),
    "rename_model": ("Rename model", "إعادة تسمية النموذج"),
    "model_name": ("Name", "الاسم"),
    "merge_name": ("Name of the new model (empty: automatic)", "اسم النموذج الجديد"),
    "rename_tip": ("Double-click to rename", "انقر نقرتين لإعادة التسمية"),
    "remove_model": ("Remove", "إزالة"),
    "no_model": ("No model selected", "لا يوجد نموذج محدد"),
    "info": ("{faces:,} triangles  |  {verts:,} vertices\nSize: {sx:.2f} x {sy:.2f} x {sz:.2f}",
             "{faces:,} مثلث  |  {verts:,} نقطة\nالأبعاد: {sx:.2f} x {sy:.2f} x {sz:.2f}"),
    "confirm_remove": ("Remove model \"{name}\" from the scene?", "إزالة النموذج \"{name}\" من المشهد؟"),
    # cut tool
    "cut_title": ("Cut tool", "أداة القطع"),
    "cut_mode": ("Selection mode", "طريقة التحديد"),
    "mode_brush": ("Brush", "فرشاة"),
    "mode_lasso": ("Lasso (freehand)", "لاسو (رسم حر)"),
    "mode_polygon": ("Points (polyline)", "نقاط موصولة"),
    "mode_island": ("Click (whole separate piece)", "نقرة (جزء منفصل كامل)"),
    "tool_repair": ("Repair", "إصلاح"),
    "tile_repair": ("Repair", "إصلاح"),
    "repair_tab": ("Repair", "إصلاح"),
    "sculpt_title": ("Sculpt brush", "فرشاة النحت"),
    "repair_tool_cut": ("Cut", "قطع"),
    "repair_tool_build": ("Add / Carve", "إضافة / حفر"),
    "repair_tool_smooth": ("Smooth", "تنعيم"),
    "sculpt_help_build": ("Left drag on the model: build up (green).  Hold Shift while dragging: carve (red).\n"
                          "Shift + wheel: size.  Ctrl + wheel: strength.  Right drag rotates.  Ctrl+Z undoes a stroke.",
                          "اسحب للإضافة، ومع Shift للحفر."),
    "sculpt_help_smooth": ("Left drag on the model: smooth (blue).  Hold Shift while dragging: strong smoothing "
                           "(purple).\nShift + wheel: size.  Ctrl + wheel: strength.  Ctrl+Z undoes a stroke.",
                           "اسحب للتنعيم، ومع Shift تنعيم قوي."),
    "sculpt_size": ("Size", "الحجم"),
    "sculpt_strength": ("Strength", "القوة"),
    "sculpt_help": ("Left drag on the model: sculpt.  Shift + wheel: brush size.  Ctrl + wheel: strength.\n"
                    "Right drag rotates, plain wheel zooms. Ctrl+Z undoes a stroke.",
                    "اسحب بالزر الأيسر للنحت. Shift + العجلة للحجم، Ctrl + العجلة للقوة."),
    "brush_size": ("Brush size", "حجم الفرشاة"),
    "through": ("Cut through (include hidden faces)", "قطع نافذ (يشمل الأوجه المخفية)"),
    "delete_sel": ("Delete selection  [Del]", "حذف المحدد  [Del]"),
    "keep_sel": ("Keep only selection", "إبقاء المحدد فقط"),
    "invert_sel": ("Invert selection", "عكس التحديد"),
    "clear_sel": ("Clear selection  [Esc]", "إلغاء التحديد  [Esc]"),
    "grow_sel": ("Grow", "توسيع"),
    "shrink_sel": ("Shrink", "تقليص"),
    "remove_islands": ("Remove small loose parts", "حذف الأجزاء الصغيرة المنفصلة"),
    "selected_count": ("Selected: {n:,} triangles", "المحدد: {n:,} مثلث"),
    "cut_help": (
        "Left mouse: select   |   Ctrl + left: deselect\n"
        "Right drag: rotate   |   Middle drag: pan   |   Wheel: zoom\n"
        "Points mode: click points, close by clicking the first point,\n"
        "double-click or Enter. Backspace removes the last point.\n"
        "Brush: Ctrl + wheel or [ ] changes the size.",
        "زر الماوس الأيسر: تحديد   |   Ctrl + أيسر: إلغاء تحديد\n"
        "سحب بالزر الأيمن: تدوير   |   الزر الأوسط: تحريك   |   العجلة: تكبير\n"
        "وضع النقاط: انقر لإضافة نقاط، وأغلق المسار بالنقر على النقطة الأولى\n"
        "أو بالنقر المزدوج أو Enter. Backspace يحذف آخر نقطة.\n"
        "الفرشاة: Ctrl + العجلة أو [ ] لتغيير الحجم."),
    "select_model_first": ("Select a model in the list first.", "اختر نموذجًا من القائمة أولاً."),
    # align tool
    "align_title": ("Alignment", "المحاذاة"),
    "fixed_model": ("Fixed model", "النموذج الثابت"),
    "floating_model": ("Floating model", "النموذج المتحرك"),
    "pick_points": ("Pick point pairs (split view)", "اختيار أزواج النقاط (عرض مقسوم)"),
    "pick_help": (
        "Left view = fixed, right view = floating.\n"
        "Click matching points in the same order on both models (at least 3).\n"
        "Right drag rotates each view, left drag also rotates.",
        "العرض الأيسر = الثابت، العرض الأيمن = المتحرك.\n"
        "انقر على نقاط متطابقة وبنفس الترتيب على النموذجين (3 نقاط على الأقل).\n"
        "السحب بالزر الأيمن أو الأيسر يدوّر كل عرض."),
    "points_status": ("Fixed points: {a}   |   Floating points: {b}", "نقاط الثابت: {a}   |   نقاط المتحرك: {b}"),
    "undo_point": ("Remove last point", "حذف آخر نقطة"),
    "clear_points": ("Clear points", "مسح النقاط"),
    "align_points": ("Align by points", "محاذاة بالنقاط"),
    "refine": ("Refine with best-fit after point alignment", "تحسين بأفضل تطابق بعد المحاذاة بالنقاط"),
    "best_fit": ("Best-fit alignment", "محاذاة أفضل تطابق (Best-fit)"),
    "auto_align": ("Auto alignment", "محاذاة تلقائية (Auto)"),
    "auto_all": ("Auto-align all visible models to fixed", "محاذاة كل النماذج الظاهرة تلقائيًا على الثابت"),
    "iterations": ("Iterations", "عدد التكرارات"),
    "need_pairs": ("Pick at least 3 point pairs (same count on both models).",
                   "اختر 3 أزواج نقاط على الأقل (نفس العدد على النموذجين)."),
    "need_two": ("Choose two different models (fixed and floating).", "اختر نموذجين مختلفين (ثابت ومتحرك)."),
    "align_result": ("Done: RMS = {rms:.4f}  |  overlap = {frac:.0%}", "تم: RMS = {rms:.4f}  |  التطابق = {frac:.0%}"),
    "working": ("Working...", "جاري العمل..."),
    # misc
    "loaded": ("Loaded {name} ({faces:,} triangles)", "تم تحميل {name} ({faces:,} مثلث)"),
    "saved": ("Saved {path}", "تم الحفظ: {path}"),
    "error": ("Error", "خطأ"),
    "unsaved_title": ("Unsaved changes", "تغييرات غير محفوظة"),
    "unsaved_msg": ("These models were changed and not saved:\n\n{names}\n\nSave them before closing?",
                    "تم تعديل هذه النماذج ولم تُحفظ:\n\n{names}\n\nهل تريد حفظها قبل الخروج؟"),
    "load_failed": ("Could not open {path}:\n{err}", "تعذر فتح {path}:\n{err}"),
    "nothing_to_undo": ("Nothing to undo", "لا يوجد ما يمكن التراجع عنه"),
    "mesh_filter": ("3D models (*.stl *.ply);;STL files (*.stl);;PLY files (*.ply);;All files (*)",
                    "نماذج ثلاثية الأبعاد (*.stl *.ply);;STL (*.stl);;PLY (*.ply);;كل الملفات (*)"),
    "save_filter": ("STL file (*.stl);;PLY file (*.ply)", "ملف STL (*.stl);;ملف PLY (*.ply)"),
    "merge": ("Merge", "دمج"),
    "merge_combine": ("Combine only (keep the surfaces as they are)", "جمع فقط"),
    "merge_fuse": ("Fuse into one connected surface (join the edges)", "دمج ولحام الحواف"),
    "merge_fuse_info": ("Where the scans overlap, the smaller scan (e.g. the scan body) is kept and the "
                        "larger one is cut away under it; the facing edges are then joined with new "
                        "triangles. No scanned point is moved.",
                        "يُحتفظ بالسكان الأصغر في منطقة التداخل وتُلحم الحواف المتقابلة."),
    "fuse_gap": ("Join gaps up to", "لحام الفراغات حتى"),
    "fuse_only_selected": ("Only join the edges inside the brush selection", "لحام الحواف المحددة فقط"),
    "fuse_selection_hint": ("Edges are joined only where they run side by side within the gap size. To "
                            "choose which edges to join, paint over them with the Cut brush (Repair > "
                            "Cut) on the models before pressing Merge.",
                            "لاختيار الحواف: حددها بفرشاة القص قبل الدمج."),
    "fuse_done": ("Fused {n} models into one surface ({joined} joined, {faces:,} triangles). "
                  "The originals are hidden.", "تم لحام {n} نماذج ({faces:,} مثلث)."),
    "fuse_not_touching": ("Some models did not meet the others (their edges are farther apart than the "
                          "gap size), so they were only combined there. Align them first or raise "
                          "\"Join gaps up to\".", "بعض النماذج لا تتلامس فلم تُلحم."),
    "merge_tip": ("Merge the selected models (Ctrl/Shift+click in the list) into one model.\n"
                  "If fewer than two are selected, all visible models are merged.\n"
                  "The original models are hidden, not deleted.",
                  "دمج النماذج المحددة في نموذج واحد."),
    "merge_need": ("Select at least two models (Ctrl+click) or show at least two models to merge.",
                   "حدد نموذجين على الأقل للدمج."),
    "merge_done": ("Merged {n} models into one ({faces:,} triangles). The originals are hidden.",
                   "تم دمج {n} نماذج ({faces:,} مثلث)."),
    "models_tip": ("Ctrl/Shift + click to select several models (for Merge).", "Ctrl + نقر لتحديد عدة نماذج."),
    "drop_hint": ("Open or drag & drop STL / PLY files here", "افتح ملفات STL أو اسحبها وأفلتها هنا"),
    "shortcut_text": (
        "Shift + middle click  Model see-through on/off\nCtrl + middle click  Hide model\nCtrl+O  Open\nCtrl+S  Save model\nCtrl+Z  Undo\nX  Cut tool\nA  Alignment tool\nS  Section view (measure gaps)\nO  Orientation\nR  Repair (fill holes, sculpt: Shift+wheel size, Ctrl+wheel strength)\nU  Path of insertion / undercuts\nI  Implant\nN  Inspect\nG  Angle (scan body direction)\nH  Flat (sharp) shading\nM  Merge models\nE  Show edges\nC  Scan colors\n"
        "1-6  Front / Back / Left / Right / Top / Bottom,  0  Isometric\nClick a face of the view cube to look at it\n"
        "B / L / P  Brush / Lasso / Points\nDel  Delete selection\nEsc  Cancel / clear selection\n"
        "Enter  Close points polyline\nBackspace  Remove last point\n[ ]  Brush size\nF  Fit all",
        "Ctrl+O  فتح\nCtrl+S  حفظ النموذج\nCtrl+Z  تراجع\nX  أداة القطع\nA  أداة المحاذاة\n"
        "B / L / P  فرشاة / لاسو / نقاط\nDel  حذف المحدد\nEsc  إلغاء / إلغاء التحديد\n"
        "Enter  إغلاق مسار النقاط\nBackspace  حذف آخر نقطة\n[ ]  حجم الفرشاة\nF  ملاءمة الكل"),
    "about_text": ("ProVixel {v}\nSTL viewer with cutting and alignment tools.",
                   "ProVixel {v}\nعارض ملفات STL مع أدوات القطع والمحاذاة."),
}


def set_language(lang: str) -> None:
    global LANG
    LANG = "ar" if lang == "ar" else "en"


def tr(key: str, **kw) -> str:
    pair = _STRINGS.get(key)
    if pair is None:
        return key
    text = pair[1] if LANG == "ar" else pair[0]
    return text.format(**kw) if kw else text
