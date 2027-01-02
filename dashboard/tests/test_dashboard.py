"""A-side browser checks. Build assets and a local 2026-06-15 snapshot first."""
from pathlib import Path
from hashlib import sha256
from urllib.parse import urlsplit
import json
import unittest
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]


class BoardChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw=(ROOT/"local/snapshot.js").read_text(encoding="utf-8")
        if '"snapshots":{}' in raw:
            cls.local_snapshot_js=raw
        else:
            payload=json.loads(raw.split("=",1)[1].strip().rstrip(";"))
            slim={
                "date": payload["date"],
                "meta": {
                    **payload["meta"],
                    "products": [],
                    "version": "csv-local",
                    "features": [],
                    "planner": "unavailable",
                    "replay_available": False,
                },
                "points": payload["points"],
                "snapshots": {},
            }
            cls.local_snapshot_js="window.THUNDER_SNAPSHOT="+json.dumps(
                slim, ensure_ascii=False, separators=(",",":")
            )+";\n"
        cls.play=sync_playwright().start()
        cls.browser=cls.play.chromium.launch()

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.play.stop()

    def setUp(self):
        self.page=self.browser.new_page(viewport={"width":1366,"height":768})
        self.page.set_default_timeout(12000)
        self.errors=[]
        self.page.on("pageerror",lambda error: self.errors.append(str(error)))

    def tearDown(self):
        self.page.close()
        self.assertFalse(self.errors)

    def offline(self):
        self.page.add_init_script(self.local_snapshot_js)
        self.page.goto((ROOT/"index.html").as_uri())
        self.page.wait_for_selector('.k-number [aria-label="2,319"]')

    def check_count(self, value):
        self.page.wait_for_selector(f'.k-number [aria-label="{value}"]')

    def serve_test_files(self):
        for rel in ["index.html","assets/version.json","assets/board.js","assets/board.css"]:
            self.page.route("https://board.test/"+rel+"*",lambda r: r.fulfill(path=ROOT/urlsplit(r.request.url).path.lstrip("/")))

    def test_asset_revision_and_open_tab_update(self):
        p=self.page
        assets=ROOT/"assets"
        version=json.loads((assets/"version.json").read_text())["version"]
        digest=sha256((assets/"board.js").read_bytes()+(assets/"board.css").read_bytes())
        self.assertEqual(version,digest.hexdigest()[:12])
        self.serve_test_files()
        p.route("https://board.test/api/**",lambda r: r.fulfill(status=404,json={}))
        p.route("https://board.test/local/snapshot.js",lambda r: r.fulfill(content_type="application/javascript; charset=utf-8",body=self.local_snapshot_js))
        p.goto("https://board.test/index.html?build=old#/live")
        self.check_count("2,319")
        p.locator(".geo.surface").wait_for()
        self.assertEqual(p.locator("h1").inner_text(),"配电网雷电监测与研判系统")
        self.assertEqual(p.locator("script[src*='board.js']").get_attribute("src"),"./assets/board.js?v="+version)
        self.assertEqual(p.locator("link[rel=stylesheet]").get_attribute("href"),"./assets/board.css?v="+version)
        self.assertTrue(p.locator("#board-update").is_hidden())
        p.route("https://board.test/assets/version.json",lambda r: r.fulfill(json={"version":"123456abcdef"}))
        p.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        notice=p.locator("#board-update")
        notice.wait_for()
        for w,h in [(1366,768),(1233,782),(1920,1080)]:
            p.set_viewport_size(dict(width=w,height=h))
            p.wait_for_timeout(150)
            box=notice.bounding_box()
            title=p.locator("h1").bounding_box()
            self.assertLess(title["x"]+title["width"],box["x"])
            self.assertLess(box["x"]+box["width"],p.locator("nav").bounding_box()["x"])
        notice.click()
        p.wait_for_url("https://board.test/index.html?build=123456abcdef#/live")
        self.check_count("2,319")
        self.assertEqual(p.locator("script[src*='board.js']").get_attribute("src"),"./assets/board.js?v=123456abcdef")
        self.assertTrue(p.locator("#board-update").is_hidden())

    def test_offline_and_history(self):
        p=self.page
        self.offline()
        p.click('a[href="#/history"]')
        self.check_count("3,101")
        p.select_option('[aria-label="线路筛选"]','FDR-05')
        self.check_count("13")
        p.select_option('[aria-label="极性筛选"]','negative')
        self.check_count("12")
        p.click('.events .event-row >> nth=0')
        self.assertTrue(p.locator('.selected-point').is_visible())
        p.click('a[href="#/forecast"]')
        p.wait_for_selector(".missing")
        p.get_by_text("逐小时",exact=True).click()
        self.assertEqual(p.locator('[aria-label="预报时段"] option').count(),24)
        p.get_by_text("每三小时",exact=True).click()
        self.assertEqual(p.locator('[aria-label="预报时段"] option').count(),8)
        p.click('.ai')
        p.wait_for_selector('.chat')
        self.assertTrue(p.locator('textarea').is_disabled())
        p.keyboard.press('Escape')

    def test_scaling_and_controls(self):
        p=self.page
        self.offline()
        for w,h in [(1366,768),(1920,1080),(2560,1440)]:
            p.set_viewport_size(dict(width=w,height=h))
            p.wait_for_timeout(150)
            layout=p.evaluate("""() => ({
                dy:document.documentElement.scrollHeight-innerHeight,
                dx:document.documentElement.scrollWidth-innerWidth,
                footer:document.querySelector('footer').getBoundingClientRect().bottom,
                curve:document.querySelector('.echart svg').getBoundingClientRect().width
            })""")
            self.assertLessEqual(max(layout["dx"],layout["dy"]),2)
            self.assertLessEqual(layout["footer"],h)
            self.assertGreater(layout["curve"],200)
        p.click('[aria-label="显示参数"]')
        p.locator('[aria-label="高斯平滑"]').uncheck()
        self.check_count("2,319")
        p.click('[aria-label="切换大图"]')
        p.wait_for_selector('.geo.wide')
        p.keyboard.press('Escape')
        p.click('[aria-label="下一帧"]')
        self.check_count("1,764")
        p.click('[aria-label="上一帧"]')
        self.check_count("2,319")
        p.click('[aria-label="播放"]')
        p.wait_for_selector('.k-number [aria-label="1,764"]')
        p.click('[aria-label="暂停"]')

    def test_metric_details_and_glass_map(self):
        p=self.page
        self.offline()
        self.assertEqual(p.locator(".stack.left section").count(),3)
        self.assertEqual(p.locator(".stack.right section").count(),3)
        p.locator(".metricCard").first.click()
        p.get_by_role("dialog",name="实况落雷次数详情").wait_for()
        self.assertEqual(p.locator(".metricChart button").count(),96)
        p.wait_for_function("()=>document.querySelector('.metricChart button.at i').getBoundingClientRect().height>45")
        self.assertIn("纵轴",p.locator(".metricSubtitle").first.inner_text())
        p.keyboard.press("ArrowRight")
        p.get_by_role("dialog",name="活跃格点详情").wait_for()
        p.get_by_text("格点分布",exact=False).first.wait_for()
        p.wait_for_timeout(450)
        p.locator(".metricScroll button").first.click()
        p.locator(".selected-point").wait_for()
        p.locator('[aria-label="取消定位"]').click()
        p.locator('.metricCard').nth(3).click()
        p.locator('.metricScroll button').first.wait_for()
        self.assertIn("148.2",p.locator('.metricScroll button').first.inner_text())
        p.keyboard.press('Escape')
        p.locator('.drillShade').wait_for(state='hidden')
        area=p.locator('.geo canvas[aria-label]').bounding_box()
        x,y=area["x"]+area["width"]/2,area["y"]+area["height"]/2
        angle=p.locator('.compass>div').get_attribute("style")
        p.mouse.move(x,y)
        p.mouse.down()
        p.mouse.move(x+80,y+25,steps=6)
        p.mouse.up()
        p.wait_for_timeout(650)
        self.assertNotEqual(angle,p.locator('.compass>div').get_attribute("style"))
        p.get_by_text("2D 热力",exact=True).click()
        p.wait_for_function("""()=>document.querySelector(".compass>div").style.transform==="rotate(0deg)" """)
        self.assertIn("rotate(0deg)",p.locator('.compass>div').get_attribute("style"))
        self.assertTrue(p.locator('[aria-label="立体高度"]').is_disabled())
        p.get_by_text("3D 柱图",exact=True).click()
        p.get_by_title('地图图层').click()
        self.assertEqual(p.locator('.floating.options input').count(),5)
        p.locator(".floating.options input").first.uncheck()
        self.check_count("2,319")
        p.locator('[aria-label="关闭图层"]').click()
        p.locator(".metricCard").nth(2).click()
        p.locator(".metricChart button").nth(52).click()
        self.check_count("1,764")

    def test_axes_pulses_and_location(self):
        p=self.page
        self.offline()
        p.locator(".pulse-readout").wait_for()
        p.get_by_text("3D 柱图",exact=True).click()
        self.assertIn("落雷次数", p.locator(".zkey").inner_text())
        self.assertIn("92", p.locator(".zline").inner_text())
        p.locator(".pulse-readout").click()
        self.assertIn("km", p.locator(".selected-point .coords").inner_text())
        p.locator('[aria-label="取消定位"]').click()
        p.locator('[aria-label="雷电脉冲"]').click()
        p.locator(".pulse-readout").wait_for(state="hidden")
        self.assertTrue(p.locator(".strike-layer").evaluate(
            "el=>!el.getContext('2d').getImageData(0,0,el.width,el.height).data.some(x=>x)"))
        self.check_count("2,319")
        p.get_by_text("2D 热力",exact=True).click()
        p.locator(".peak-label").click()
        self.assertIn("格点 2806",p.locator(".selected-point").inner_text())
        self.assertIn("X 75 km",p.locator(".selected-point").inner_text())
        self.assertIn("Y 79 km",p.locator(".selected-point").inner_text())
        p.locator('[aria-label="取消定位"]').click()
        # Switching views does not navigate, open a new page or replace the selected instant.
        p.get_by_text("3D 柱图",exact=True).click()
        p.get_by_text("2D 热力",exact=True).click()
        p.get_by_role("button",name="雷电脉冲").click()
        p.wait_for_selector(".geo.plan")
        p.get_by_role("button",name="雷电脉冲").click()
        p.locator(".pulse-readout").wait_for(state="hidden")
        self.assertTrue(p.locator('[aria-label="立体高度"]').is_disabled())

    def test_shared_view_float_peak_and_ties(self):
        p=self.page
        self.offline()
        url=p.url
        peak=p.locator(".peak-label")
        p.wait_for_selector(".peak-label[data-cell='2806']")
        self.assertIn("92 次",peak.inner_text())
        self.assertIn("X 75 km",peak.inner_text())
        self.assertIn("Y 79 km",peak.inner_text())
        p.get_by_text("3D 柱图",exact=True).click()
        # The marker follows the same translated top as the prism. Its value does not oscillate.
        p.wait_for_timeout(700)
        marker=p.locator(".peak-marker")
        y0=marker.bounding_box()["y"]
        p.wait_for_function("y=>Math.abs(document.querySelector('.peak-marker').getBoundingClientRect().y-y)>1",arg=y0)
        self.assertIn("92 次",peak.inner_text())
        p.locator('[aria-label="格柱漂浮"]').uncheck()
        p.wait_for_timeout(300)
        frozen=marker.bounding_box()["y"]
        p.wait_for_timeout(300)
        self.assertAlmostEqual(frozen,marker.bounding_box()["y"],places=2)
        peak.click()
        p.get_by_text("2D 热力",exact=True).click()
        p.locator(".geo.plan").wait_for()
        self.assertIn("2806",p.locator(".selected-point").inner_text())
        self.assertEqual(p.url,url)
        self.assertEqual(len(p.context.pages),1)
        p.click('[aria-label="切换大图"]')
        p.get_by_text("3D 柱图",exact=True).click()
        self.assertIn("2806",p.locator(".selected-point").inner_text())
        p.keyboard.press("Escape")
        self.assertEqual(p.url,url)
        p.click('[aria-label="下一帧"]')
        p.wait_for_selector(".peak-label[data-cell='2809']")
        self.assertIn("50 次",peak.inner_text())
        p.click('[aria-label="下一帧"]')
        self.assertIn("2 格并列",peak.inner_text())
        p.select_option('[aria-label="起报时刻"]','43')
        self.check_count("0")
        self.assertEqual(peak.count(),0)
        self.assertIn("无落雷",p.locator(".empty-peak").inner_text())

    def test_map_theme_and_scale_across_views(self):
        self.offline()
        p=self.page
        def theme():
            return p.locator(".geo").evaluate("""el=>{
                const style=(q)=>getComputedStyle(el.querySelector(q))
                return [getComputedStyle(el).backgroundImage,style('.compass').background,
                  style('.peak-label').background,style('.map-key').background,
                  style('.zline').backgroundImage,style('.view-switch').background,
                  style('.view-switch [aria-pressed=true]').color,
                  style('.map-caption h2').color]
            }""")
        original=theme()
        p.locator(".summit[data-cell='2878']").wait_for()
        p.get_by_role("button",name="单格次数",exact=True).click()
        p.wait_for_timeout(500)
        def plate():
            return p.locator('.terrain-base').evaluate("""c=>{
                const ctx=c.getContext('2d')
                const x=Math.floor(c.width*.2),y=Math.floor(c.height*.52)
                return Array.from(ctx.getImageData(x,y,10,10).data)
            }""")
        base=plate()
        self.assertGreater(sum(base),70000)
        for label in ('3D 柱图','2D 热力','3D 地形'):
            p.get_by_text(label,exact=True).click()
            p.wait_for_timeout(760)
            self.assertEqual(theme(),original)
            self.assertIn('92',p.locator('.zline').inner_text())
            self.assertEqual(p.locator('.peak-label').get_attribute('data-cell'),'2806')
            self.assertEqual(p.locator('.step-select button[aria-pressed=true]').count(),1)
            if label=='3D 柱图':
                self.assertEqual(plate(),base)
                p.get_by_role('button',name='静止格柱').click()
                self.assertFalse(p.get_by_role('switch',name='格柱漂浮').is_checked())
            if label=='2D 热力':
                self.assertIn("色阶",p.locator(".zkey").inner_text())
                peak=p.locator(".peak-label").bounding_box()
                canvas=p.locator(".terrain-base").bounding_box()
                ratio=canvas["width"]/p.locator(".terrain-base").evaluate("el=>el.clientWidth")
                grid_left=canvas["x"]+(canvas["width"]-(canvas["height"]-186*ratio)*71/65)/2+25*ratio
                self.assertLess(peak["x"]+peak["width"],grid_left-56*ratio)
                p.get_by_role("button",name="平滑密度",exact=True).click()
                self.assertIn("相对密度",p.locator(".zkey").inner_text())
                p.get_by_role("button",name="单格次数",exact=True).click()
        self.assertEqual(plate(),base)

    def test_stepped_cells_and_density(self):
        p=self.page
        self.offline()
        p.locator(".geo.surface").wait_for()
        self.assertIn("相对密度",p.locator(".zkey").inner_text())
        self.assertFalse(p.get_by_text("模拟地貌",exact=True).count())
        p.locator(".summit[data-cell='2878']").click()
        self.assertIn("100.0%", p.locator(".selected-point").inner_text())
        self.assertIn("88 次",p.locator(".selected-point").inner_text())
        p.get_by_role("button",name="单格次数",exact=True).click()
        self.assertIn("落雷次数",p.locator(".zkey").inner_text())
        self.assertTrue(p.get_by_role('switch',name='波浪起伏').is_disabled())
        self.assertTrue(p.locator('[aria-label="波浪幅度"]').is_disabled())
        self.assertNotIn("相对密度",p.locator(".selected-point").inner_text())
        self.assertIn("88 次",p.locator(".selected-point").inner_text())
        self.assertIn("92",p.locator(".zline").inner_text())
        p.locator('[aria-label="取消定位"]').click()
        p.locator(".summit[data-cell='2244']").click()
        self.assertIn("31 次",p.locator(".selected-point").inner_text())
        p.locator('[aria-label="取消定位"]').click()
        p.get_by_role("button",name="雷电脉冲").click()
        p.get_by_title("地图图层").click()
        self.assertEqual(p.locator('.floating.options input').count(),5)
        for label in ('线路走向','重点线路','风险杆塔','实况落雷'):
            p.get_by_role('checkbox', name=label).uncheck()
        p.locator('[aria-label="关闭图层"]').click()
        p.wait_for_timeout(650)
        mark=p.locator(".peak-marker")
        pt=mark.bounding_box()
        ratio=p.viewport_size['width']/1920
        # Both the cap and its vertical face must pick the measured prism.
        for dy in [1,9]:
            p.mouse.move(pt["x"],pt["y"]+dy*ratio)
            p.locator(".hover").wait_for()
            self.assertIn("2806",p.locator(".hover").inner_text())
            self.assertIn("92 次",p.locator(".hover").inner_text())
        p.mouse.click(pt["x"],pt["y"]+9*ratio)
        self.assertIn("格点 2806",p.locator(".selected-point").inner_text())
        p.mouse.move(15,15)
        p.wait_for_timeout(450)
        self.assertAlmostEqual(mark.bounding_box()["y"],pt["y"],delta=0.25)
        p.locator('[aria-label="立体高度"]').fill("50")
        p.wait_for_timeout(380)
        self.assertGreater(mark.bounding_box()["y"],pt["y"]+40)
        self.assertIn("92 次",p.locator(".peak-label").inner_text())
        p.get_by_role("button",name="平滑密度",exact=True).click()
        self.assertIn("相对密度",p.locator(".selected-point").inner_text())
        self.assertIn("92 次",p.locator(".selected-point").inner_text())
        p.click('[aria-label="下一帧"]')
        p.wait_for_selector(".peak-label[data-cell='2809']")
        p.wait_for_timeout(650)
        self.assertIn("50 次",p.locator(".peak-label").inner_text())
        p.select_option('[aria-label="起报时刻"]','43')
        p.locator('.empty-peak').wait_for()
        self.assertEqual(p.locator(".summit").count(),0)

    def test_full_line_list(self):
        self.offline()
        p=self.page
        p.locator(".showRanking").click()
        self.assertEqual(p.locator(".ranking-modal .event-row").count(),10)
        p.locator(".ranking-modal .event-row").filter(has_text="FDR-05").click()
        self.assertIn("FDR-05",p.locator(".lineSelected").inner_text())
        self.assertIn("295",p.locator(".lineSelected").inner_text())
        self.check_count("2,319")

    def test_terrace_animation_and_selection(self):
        self.offline()
        p=self.page
        p.locator('.geo.surface').wait_for()
        self.assertIn("相对密度",p.locator('.zkey').inner_text())
        self.assertTrue(p.get_by_role("switch",name="波浪起伏").is_checked())
        peak=p.locator(".peak-label")
        before=peak.inner_text()
        p.get_by_role("button",name="雷电脉冲").click()
        p.get_by_title("地图图层").click()
        for label in ('线路走向','重点线路','风险杆塔','实况落雷'):
            p.get_by_role('checkbox', name=label).uncheck()
        p.locator('[aria-label="关闭图层"]').click()
        terrain=p.locator(".geo canvas[aria-label]")
        p.wait_for_timeout(700)
        # Sample only the canvas, so chart or pulse animation cannot pass this test.
        def surface_pixels():
            return terrain.evaluate("""canvas=>{
              const s=document.createElement("canvas")
              s.width=100;s.height=70
              const ctx=s.getContext("2d")
              ctx.drawImage(canvas,0,0,100,70)
              return Array.from(ctx.getImageData(0,0,100,70).data)
            }""")
        original=surface_pixels()
        p.wait_for_timeout(420)
        later=surface_pixels()
        self.assertGreater(sum(abs(a-b)>8 for a,b in zip(original,later)),100)
        self.assertEqual(before,peak.inner_text())
        # Alpha traces the moving silhouette, independent of colour or glints.
        self.assertGreater(sum(abs(a-b)>5 for a,b in zip(original[3::4],later[3::4])),15)
        p.locator('[aria-label="波浪幅度"]').fill('0')
        p.wait_for_timeout(350)
        calm=surface_pixels()
        p.wait_for_timeout(230)
        self.assertEqual(calm,surface_pixels())
        p.locator('[aria-label="波浪幅度"]').fill('80')
        p.wait_for_timeout(400)
        self.assertNotEqual(calm,surface_pixels())
        p.get_by_role("switch",name="波浪起伏").uncheck()
        p.wait_for_timeout(550)
        frozen=surface_pixels()
        p.wait_for_timeout(390)
        self.assertEqual(frozen,surface_pixels())
        self.assertEqual(calm,frozen)
        self.assertTrue(p.locator('[aria-label="波浪幅度"]').is_disabled())
        peak.click()
        self.assertIn("格点 2806",p.locator(".selected-point").inner_text())
        for mode in ["2D 热力","3D 柱图","3D 地形"]:
            p.get_by_text(mode,exact=True).click()
            self.assertIn("2806",p.locator(".selected-point").inner_text())
            self.assertEqual(before,peak.inner_text())
        p.click('[aria-label="下一帧"]')
        p.wait_for_selector(".peak-label[data-cell='2809']")
        self.check_count("1,764")
        p.select_option('[aria-label="起报时刻"]','43')
        p.wait_for_selector('.empty-peak')
        p.wait_for_timeout(450)
        self.assertEqual(sum(surface_pixels()),0)

    def test_historic_peak_follows_filters(self):
        self.offline()
        p=self.page
        p.click('a[href="#/history"]')
        p.wait_for_selector(".peak-label[data-cell='2877']")
        self.assertIn("57 次",p.locator(".peak-label").inner_text())
        p.select_option('[aria-label="线路筛选"]','FDR-05')
        p.select_option('[aria-label="极性筛选"]','negative')
        self.check_count("12")
        peak=p.locator(".peak-label").inner_text()
        self.assertIn("2032",peak)
        p.get_by_text('2D 热力',exact=True).click()
        self.assertEqual(peak,p.locator(".peak-label").inner_text())
        self.assertEqual(p.locator('[aria-label="线路筛选"]').input_value(),'FDR-05')
        self.assertEqual(p.locator('[aria-label="极性筛选"]').input_value(),'negative')

    def test_gateway_contract_in_isolation(self):
        # Synthetic values exercise UI branching only. No test responses in production.
        p=self.page
        stamp="2026-06-15T12:45:00"
        key=dict(version="test",product="near",head=1,model_version="test",frame_time=stamp,frame_id=1395)
        def respond(route):
            path=urlsplit(route.request.url).path
            if path=="/api/meta":
                data=dict(shape=[65,71],version="test",products=[dict(product="near",date="2026-06-15",frame_ids=[1395])],lines=[],planner="rule",features=["getFrame","chat"])
            elif path=="/api/observations/events":
                data=dict(version="test",total=0,next_offset=None,items=[])
            elif path=="/api/frame":
                data=dict(**key,forecast=dict(**key,prob=[.5]*4615,valid_start=stamp,valid_end="2026-06-15T15:45:00",threshold=.4,verification=dict(tp=2,fp=3,fn=0,csi=.4,pod=1,far=.6)),
                    lines=dict(**key,rank=[],level_distribution=dict(red=0,orange=0,yellow=0,blue=0)))
            elif path=="/api/chat":
                data=dict(answer="test-tool-answer",plan=[],steps=[],sources=[],trace_id="t")
            elif path=="/api/reports":
                data=dict(**key,markdown="test-report",evidence=[])
            else:
                return route.abort()
            route.fulfill(json=data)
        p.route("https://board.test/api/**",respond)
        self.serve_test_files()
        p.goto("https://board.test/index.html#/forecast")
        p.wait_for_selector(".metrics")
        self.check_count("50.0")
        self.assertIn("50.00%",p.locator(".peak-label").inner_text())
        self.assertIn("预测概率",p.locator(".zkey").inner_text())
        self.assertFalse(p.locator(".step-select").count())
        self.assertTrue(p.get_by_role('switch',name='波浪起伏').is_disabled())
        self.assertIn("4615 格并列",p.locator(".peak-label").inner_text())
        p.locator(".metricCard").first.click()
        p.locator(".metricScroll button").first.click()
        p.wait_for_selector(".selected-point")
        p.locator('[aria-label="取消定位"]').click()
        p.click(".ai")
        p.fill("textarea","test")
        p.click('[aria-label="发送"]')
        p.get_by_text("test-tool-answer",exact=False).first.wait_for()
        p.get_by_text("生成当前报告").click()
        p.get_by_text("test-report",exact=True).wait_for()

    def test_m6_markdown_xss_citations_and_sse_stream(self):
        p=self.page
        stamp="2026-06-15T12:45:00"
        key=dict(version="test",product="near",head=1,model_version="test",frame_time=stamp,frame_id=1395)
        sync_chat_calls=[]
        stream_bodies=[]
        stream_headers=[]
        md_answer=(
            "## 核心研判结论\n"
            "恶意注入测试：<script>window.__xss=1</script> 与 <img src=x onerror=\"window.__xss=2\"> 及 `'\"&` 符号。\n\n"
            "| 线路 | 风险分 | 等级 | 依据 |\n"
            "| :--- | ---: | :---: | :--- |\n"
            "| **FDR-05** | `0.6772` | 红色 | [E1] |\n\n"
            "- 建议执行防雷措施 [M004]，规程依据见 [R004]。\n"
        )
        sse_turn1=(
            'event: agent_status\n'
            'data: {"agent":"orchestrator","phase":"dispatch","rationale":"解析多线风险与措施诉求"}\n\n'
            'event: answer_chunk\n'
            f'data: {json.dumps({"delta": md_answer[:36]}, ensure_ascii=False)}\n\n'
            'event: answer_chunk\n'
            f'data: {json.dumps({"delta": md_answer[36:]}, ensure_ascii=False)}\n\n'
            'event: done\n'
            + 'data: ' + json.dumps({
                "version": "test",
                "request_id": "req-sse-1",
                "answer": md_answer,
                "plan": ["orchestrator -> action_report"],
                "steps": ["assess_lines_risk", "lookup_measures_and_regulations"],
                "sources": ["E1", "R004"],
                "trace_id": "tr-m6-1",
                "report_id": None,
                "planner": "llm",
                "selection": None,
                "status": "answered",
                "agents_invoked": ["forecast_risk", "action_report"],
                "memories_used": ["mem-1"],
                "suggestions": [
                    {
                        "label": "📍 按当前大屏时刻查询",
                        "message": "按当前大屏时刻评估 FDR-05 风险",
                        "attach_context": True,
                    }
                ],
            }, ensure_ascii=False) + '\n\n'
        )

        def respond(route):
            path=urlsplit(route.request.url).path
            if path=="/api/meta":
                data=dict(
                    shape=[65,71],
                    version="test",
                    contract_version="1.1.0",
                    products=[dict(product="near",date="2026-06-15",frame_ids=[1395])],
                    lines=[dict(line_id="FDR-05",tower_count=295,towers=[])],
                    planner="llm",
                    features=["getFrame","chat","chatStream","listMemories","deleteMemory","getTrace","getRegulation"],
                )
            elif path=="/api/observations/events":
                data=dict(version="test",total=0,next_offset=None,items=[])
            elif path=="/api/frame":
                data=dict(**key,forecast=dict(**key,prob=[.5]*4615,valid_start=stamp,valid_end="2026-06-15T15:45:00",threshold=.4,verification=dict(tp=2,fp=3,fn=0,csi=.4,pod=1,far=.6)),
                    lines=dict(**key,rank=[],level_distribution=dict(red=0,orange=0,yellow=0,blue=0)))
            elif path=="/api/chat":
                sync_chat_calls.append(route.request.post_data_json)
                return route.abort()
            elif path=="/api/chat/stream":
                stream_bodies.append(route.request.post_data_json)
                stream_headers.append(dict(route.request.headers))
                return route.fulfill(
                    status=200,
                    headers={"Content-Type": "text/event-stream; charset=utf-8"},
                    body=sse_turn1,
                )
            elif path=="/api/traces/tr-m6-1":
                data=dict(
                    version="test",
                    request_id="req-tr-1",
                    trace_id="tr-m6-1",
                    status="answered",
                    steps=[
                        dict(iteration=1,agent="orchestrator",tool="inspect_system_capabilities",query_summary="自检目录",ok=True,summary="ok",elapsed_ms=1.2,sources=["capabilities"],error=None),
                        dict(iteration=2,agent="obs_env",tool="query_lightning_activity",query_summary="查实况",ok=True,summary="落雷13次",elapsed_ms=2.4,sources=["observations"],error=None),
                        dict(iteration=3,agent="action_report->forecast_risk",tool="assess_lines_risk",query_summary="协查理由：共享账本尚无FDR-05定级",ok=True,summary="FDR-05 红色 0.6772",elapsed_ms=3.1,sources=["E1"],error=None),
                        dict(iteration=4,agent="action_report",tool="lookup_measures_and_regulations",query_summary="匹配措施",ok=True,summary="推荐 M004",elapsed_ms=1.8,sources=["R004"],error=None),
                    ],
                    evidence=[
                        dict(
                            id="E1",
                            tool="assess_lines_risk",
                            source="lines/FDR-05",
                            version="test",
                            model_version="test",
                            query_summary="FDR-05 @ 12:45",
                            result_summary="风险分 0.6772（红色），推荐措施 M004",
                            reg_ids=["R004"],
                            regulations=[dict(reg_id="R004",title="配电网防雷技术导则",code="DL/T 401")],
                        )
                    ],
                )
            elif path=="/api/regulations/R004":
                data=dict(
                    version="test",
                    request_id="req-reg-4",
                    reg_id="R004",
                    title="配电网防雷技术导则",
                    code="DL/T 401",
                    issuer="能源局",
                    year=2023,
                    relevant_content="10kV多雷区线路宜安装金属氧化物避雷器。",
                    citation="DL/T 401-2023 第5.2条",
                )
            else:
                return route.abort()
            route.fulfill(json=data)

        p.route("https://board.test/api/**",respond)
        self.serve_test_files()
        p.goto("https://board.test/index.html#/forecast")
        p.wait_for_selector(".metrics")
        p.click(".ai")
        p.wait_for_selector(".chat")

        # Turn 1: unchecked context sends board_hint over SSE /api/chat/stream
        p.fill("textarea","FDR-05 风险如何？")
        p.click('[aria-label="发送"]')
        p.locator(".chat .md-table").wait_for()
        self.assertEqual(len(sync_chat_calls),0)
        self.assertEqual(len(stream_bodies),1)
        self.assertNotIn("context",stream_bodies[0])
        self.assertEqual(
            stream_bodies[0]["board_hint"],
            {"time": stamp, "product": "near", "head": 1},
        )
        self.assertTrue(stream_headers[0].get("x-session-id"))
        self.assertTrue(stream_headers[0].get("idempotency-key"))

        # Verify strict XSS escaping: zero injected script/img tags or JS execution
        self.assertIsNone(p.evaluate("() => window.__xss ?? null"))
        self.assertEqual(p.locator(".chat .md-body script").count(),0)
        self.assertEqual(p.locator(".chat .md-body img").count(),0)
        self.assertIn("<script>window.__xss=1</script>",p.locator(".chat .md-body").inner_text())

        # Verify GFM table, bold, code, headings, and clickable cite-pills
        self.assertEqual(p.locator(".chat .md-body h2").inner_text(),"核心研判结论")
        self.assertIn("0.6772",p.locator(".chat .md-table code").inner_text())
        self.assertEqual(p.locator('.chat button.cite-pill[data-cite="E1"]').inner_text(),"[E1]")
        self.assertEqual(p.locator('.chat button.cite-pill[data-cite="M004"]').inner_text(),"[M004]")
        self.assertEqual(p.locator('.chat button.cite-pill[data-cite="R004"]').inner_text(),"[R004]")

        # Clicking [E1] opens ToolEvidence, loads trace, highlights E1, and shows friendly agent role badges
        p.locator('.chat button.cite-pill[data-cite="E1"]').click()
        p.locator('.chat .source-detail.is-highlighted').wait_for()
        evidence_text=p.locator(".chat details.evidence").inner_text()
        self.assertIn("总控",evidence_text)
        self.assertIn("实况与气象智能体",evidence_text)
        self.assertIn("运维处置与报告智能体",evidence_text)
        self.assertIn("🤝 跨智能体单向协查",evidence_text)

        # Clicking [R004] expands regulation detail and fetches /api/regulations/R004
        p.locator('.chat button.cite-pill[data-cite="R004"]').click()
        p.get_by_text("10kV多雷区线路宜安装金属氧化物避雷器。",exact=False).wait_for()

        # Turn 2: test controlled live SSE stream for in-flight Multi-Agent timeline + SuggestionChip attach_context
        p.evaluate("""() => {
            const origFetch = window.fetch.bind(window);
            window.__sseQueue = [];
            window.fetch = (input, init) => {
                const url = typeof input === 'string' ? input : input.url;
                if (url.includes('/api/chat/stream')) {
                    window.__lastStreamBody = JSON.parse(init.body);
                    const enc = new TextEncoder();
                    const stream = new ReadableStream({
                        start(ctrl) {
                            window.__pushSse = (txt) => ctrl.enqueue(enc.encode(txt));
                            window.__closeSse = () => ctrl.close();
                            for (const item of window.__sseQueue) ctrl.enqueue(enc.encode(item));
                        }
                    });
                    return Promise.resolve(new Response(stream, {
                        status: 200,
                        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
                    }));
                }
                return origFetch(input, init);
            };
        }""")
        p.locator(".chat .suggestion-chip").filter(has_text="按当前大屏时刻查询").click()
        p.wait_for_function("() => !!window.__pushSse")
        sent2=p.evaluate("() => window.__lastStreamBody")
        self.assertEqual(sent2["context"],{"time": stamp, "product": "near", "head": 1})

        p.evaluate("""() => {
            window.__pushSse(
                'event: agent_status\\n' +
                'data: {"agent":"action_report","phase":"peer_consultation","target":"forecast_risk","rationale":"共享账本尚无FDR-05在12:45的风险等级，需先定级"}\\n\\n' +
                'event: tool_step\\n' +
                'data: {"iteration":1,"agent":"action_report->forecast_risk","tool":"assess_lines_risk","query_summary":"FDR-05","ok":true,"summary":"红色 0.6772","elapsed_ms":4.5,"sources":["E1"],"error":null}\\n\\n' +
                'event: answer_chunk\\n' +
                'data: {"delta":"正在流式输出核验结论…"}\\n\\n'
            );
        }""")
        live_bar=p.locator(".chat .collab-live")
        live_bar.wait_for()
        live_text=live_bar.inner_text()
        self.assertIn("🤝",live_text)
        self.assertIn("共享账本尚无FDR-05在12:45的风险等级，需先定级",live_text)
        self.assertIn("assess_lines_risk",live_text)
        p.get_by_text("正在流式输出核验结论…",exact=False).wait_for()

        p.evaluate("""() => {
            window.__pushSse(
                'event: done\\n' +
                'data: ' + JSON.stringify({
                    version: "test",
                    request_id: "req-sse-2",
                    answer: "已按大屏时刻完成 **FDR-05** 研判 [E1]。",
                    plan: [],
                    steps: [],
                    sources: ["E1"],
                    trace_id: "tr-m6-1",
                    report_id: null,
                    planner: "llm",
                    selection: null,
                    status: "answered"
                }) + '\\n\\n'
            );
            window.__closeSse();
        }""")
        p.get_by_text("已按大屏时刻完成",exact=False).wait_for()
        live_bar.wait_for(state="hidden")

    def test_m6_memory_center_ui_wiring(self):
        p=self.page
        stamp="2026-06-15T12:45:00"
        key=dict(version="test",product="near",head=1,model_version="test",frame_time=stamp,frame_id=1395)
        memory_headers=[]
        deleted_ids=[]
        items=[
            dict(memory_id="mem-1",kind="watchlist",topic_key="watchlist:primary",content="重点盯防 FDR-05 与 FDR-07",line_ids=["FDR-05","FDR-07"],importance=5,updated_at="2026-06-15T12:45:00"),
            dict(memory_id="mem-2",kind="preference",topic_key="pref:table",content="回答优先采用 Markdown 对比表格",line_ids=[],importance=4,updated_at="2026-06-15T12:46:00"),
            dict(memory_id="mem-3",kind="domain_note",topic_key="note:fdr05",content="FDR-05 东段已完成接地电阻改造",line_ids=["FDR-05"],importance=3,updated_at="2026-06-15T12:47:00"),
        ]
        episodes=[
            dict(episode_id="ep-1",session_id="sess-prev",turn_start=1,turn_end=6,data_version="test",time_anchor=stamp,line_ids=["FDR-05"],summary_text="上次会话排查了 6月15日12:45 FDR-05 红色风险并生成措施建议。",created_at="2026-06-15T12:50:00"),
        ]

        def respond(route):
            path=urlsplit(route.request.url).path
            method=route.request.method
            if path=="/api/meta":
                data=dict(
                    shape=[65,71],
                    version="test",
                    contract_version="1.1.0",
                    products=[dict(product="near",date="2026-06-15",frame_ids=[1395])],
                    lines=[],
                    planner="llm",
                    features=["getFrame","chat","chatStream","listMemories","deleteMemory"],
                )
            elif path=="/api/observations/events":
                data=dict(version="test",total=0,next_offset=None,items=[])
            elif path=="/api/frame":
                data=dict(**key,forecast=dict(**key,prob=[.5]*4615,valid_start=stamp,valid_end="2026-06-15T15:45:00",threshold=.4,verification=None),
                    lines=dict(**key,rank=[],level_distribution=dict(red=0,orange=0,yellow=0,blue=0)))
            elif path=="/api/memories" and method=="GET":
                memory_headers.append(dict(route.request.headers))
                data=dict(version="test",request_id="req-mem-list",items=list(items),episodes=episodes)
            elif path.startswith("/api/memories/") and method=="DELETE":
                mid=path.rsplit("/",1)[-1]
                memory_headers.append(dict(route.request.headers))
                deleted_ids.append(mid)
                items[:] = [m for m in items if m["memory_id"] != mid]
                data=dict(version="test",request_id="req-mem-del",memory_id=mid,deleted=True)
            else:
                return route.abort()
            route.fulfill(json=data)

        p.route("https://board.test/api/**",respond)
        self.serve_test_files()
        p.goto("https://board.test/index.html#/forecast")
        p.wait_for_selector(".ai")
        p.click(".ai")
        mem_btn=p.get_by_role("button",name="记忆库")
        mem_btn.wait_for()
        mem_btn.click()

        drawer=p.locator(".chat .memory-drawer")
        drawer.wait_for()
        drawer.locator(".memory-card").first.wait_for()
        text=drawer.inner_text()
        self.assertIn("重点关注",text)
        self.assertIn("汇报偏好",text)
        self.assertIn("运维备注",text)
        self.assertIn("重点盯防 FDR-05 与 FDR-07",text)
        self.assertIn("回答优先采用 Markdown 对比表格",text)
        self.assertIn("上次会话排查了 6月15日12:45 FDR-05 红色风险",text)
        self.assertTrue(memory_headers[0].get("x-session-id"))

        # Click 遗忘 on the first memory item
        drawer.get_by_role("button",name="遗忘").first.click()
        p.wait_for_function("() => !document.querySelector('.chat .memory-drawer').innerText.includes('重点盯防 FDR-05 与 FDR-07')")
        self.assertEqual(deleted_ids,["mem-1"])
        self.assertEqual(memory_headers[1].get("x-session-id"),memory_headers[0].get("x-session-id"))
        self.assertIn("回答优先采用 Markdown 对比表格",drawer.inner_text())

        # Toggle Memory Center closed
        mem_btn.click()
        drawer.wait_for(state="hidden")

    def test_research_workbench_3col_sessions_thread_spine_and_streaming_report(self):
        p=self.page
        p.set_viewport_size({"width":1920,"height":1080})
        stamp="2026-06-15T12:45:00"
        key=dict(version="test",product="near",head=1,model_version="m-near-v1",frame_time=stamp,frame_id=1395)
        patch_calls=[]
        delete_calls=[]
        sessions_db=[
            dict(
                session_id="sess-pinned",
                title="FDR-05 重点走廊复盘",
                preview_text="6月15日12:45 FDR-05 红色风险与防雷措施",
                turn_count=1,
                report_count=1,
                latest_report_id="rep-1395",
                pinned=True,
                context_version="test",
                created_at="2026-06-15T12:40:00",
                updated_at="2026-06-15T12:46:00",
            ),
            dict(
                session_id="sess-old",
                title="6月10日历史落雷排查",
                preview_text="查询历史落雷分布",
                turn_count=2,
                report_count=0,
                latest_report_id=None,
                pinned=False,
                context_version="test",
                created_at="2026-06-10T09:00:00",
                updated_at="2026-06-10T09:15:00",
            ),
        ]
        full_report_md=(
            "# 雷电风险预警报告\n\n"
            "## 一、概况\n\n起报 2026-06-15T12:45:00，产品 near，预报头 1。[E1]\n\n"
            "## 二、风险研判\n\n起报前一小时全域落雷 2319 次。[E2] 格点最高概率 0.50。[E3]\n\n"
            "## 三、重点线路\n\n"
            "| 名次 | 线路 | 风险分 | 等级 | 暴露 / 总塔数 |\n"
            "|---:|---|---:|---|---:|\n"
            "| 1 | FDR-05 | 0.6772 | 红 | 218 / 295 |\n\n"
            "## 四、措施建议\n\n**红色** [E5]\n\n- 核查避雷器工况（M004）。\n\n"
            "## 五、说明\n\n2 km 格点分析仅供教学。[E1]\n"
        )
        saved_report=dict(
            **key,
            request_id="req-rep-1395",
            report_id="rep-1395",
            created_at="2026-06-15T12:46:00",
            trace_id="tr-rep-1395",
            markdown=full_report_md,
            evidence=[
                dict(
                    id="E1",
                    tool="get_data_capabilities",
                    source="manifest.json",
                    version="test",
                    model_version="m-near-v1",
                    query_summary="near/1 @ 12:45",
                    result_summary="阈值 0.4",
                )
            ],
        )

        def respond(route):
            parsed=urlsplit(route.request.url)
            path=parsed.path
            method=route.request.method
            if path=="/api/meta":
                data=dict(
                    shape=[65,71],
                    version="test",
                    contract_version="1.1.0",
                    products=[dict(product="near",date="2026-06-15",frame_ids=[1395])],
                    lines=[dict(line_id="FDR-05",tower_count=295,towers=[])],
                    planner="llm",
                    features=[
                        "getFrame","chat","chatStream","createReport","createReportStream",
                        "listReports","getReport","listMessages","listSessions",
                        "updateSession","deleteSession","listMemories","getTrace",
                    ],
                )
            elif path=="/api/observations/events":
                data=dict(version="test",total=0,next_offset=None,items=[])
            elif path=="/api/frame":
                data=dict(
                    **key,
                    forecast=dict(**key,prob=[.5]*4615,valid_start=stamp,valid_end="2026-06-15T15:45:00",threshold=.4,verification=None),
                    lines=dict(**key,rank=[],level_distribution=dict(red=1,orange=0,yellow=0,blue=0)),
                )
            elif path=="/api/sessions" and method=="GET":
                from urllib.parse import parse_qs
                q=(parse_qs(parsed.query).get("q") or [""])[0].lower()
                filtered=[s for s in sessions_db if not q or q in s["title"].lower() or q in s["preview_text"].lower()]
                data=dict(version="test",request_id="req-sess-list",items=filtered,total=len(filtered),next_offset=None)
            elif path.startswith("/api/sessions/") and path.endswith("/messages") and method=="GET":
                sid=path.split("/")[3]
                data=dict(
                    version="test",
                    request_id="req-hist",
                    session_id=sid,
                    total=1,
                    next_offset=None,
                    items=[
                        dict(
                            message_id="m-1",
                            message="评估 FDR-05 走廊风险并给出处置建议",
                            created_at="2026-06-15T12:45:10",
                            trace_steps=[
                                dict(
                                    iteration=1,
                                    agent="action_report->forecast_risk",
                                    tool="assess_lines_risk",
                                    query_summary="单向协查 FDR-05 风险等级",
                                    ok=True,
                                    summary="FDR-05 红色 0.6772（218/295 基暴露）",
                                    elapsed_ms=3.2,
                                    sources=["predictions/near", "tables/lines.parquet"],
                                    error=None,
                                ),
                            ],
                            response=dict(
                                version="test",
                                request_id="req-c-1",
                                answer="经核验，**FDR-05** 为红色风险 `0.6772` [E1]。",
                                plan=["命中关注记忆，由处置智能体单向协查风险智能体"],
                                steps=["assess_lines_risk"],
                                sources=["predictions/near", "tables/lines.parquet"],
                                trace_id="tr-rep-1395",
                                report_id="rep-1395",
                                planner="llm",
                                selection=None,
                                status="answered",
                                agents_invoked=["action_report->forecast_risk"],
                                memories_used=["mem-1"],
                            ),
                        )
                    ],
                )
            elif path.startswith("/api/sessions/") and method=="PATCH":
                sid=path.rsplit("/",1)[-1]
                body=route.request.post_data_json
                patch_calls.append((sid, body))
                for s in sessions_db:
                    if s["session_id"]==sid:
                        if body.get("title") is not None:
                            s["title"]=body["title"]
                        if body.get("pinned") is not None:
                            s["pinned"]=bool(body["pinned"])
                        data=dict(s)
                        break
                else:
                    return route.fulfill(status=404,json={"error":"not found","code":"NOT_FOUND","request_id":"r404"})
            elif path.startswith("/api/sessions/") and method=="DELETE":
                sid=path.rsplit("/",1)[-1]
                delete_calls.append(sid)
                sessions_db[:] = [s for s in sessions_db if s["session_id"]!=sid]
                data=dict(version="test",request_id="req-del",session_id=sid,deleted=True)
            elif path=="/api/reports" and method=="GET":
                data=dict(
                    version="test",
                    request_id="req-rlist",
                    total=1,
                    next_offset=None,
                    items=[
                        dict(
                            version="test",
                            report_id="rep-1395",
                            created_at="2026-06-15T12:46:00",
                            frame_time=stamp,
                            frame_id=1395,
                            product="near",
                            head=1,
                            model_version="m-near-v1",
                        )
                    ],
                )
            elif path=="/api/reports/rep-1395" and method=="GET":
                data=saved_report
            elif path=="/api/traces/tr-rep-1395" and method=="GET":
                data=dict(
                    version="test",
                    request_id="req-tr-rep",
                    trace_id="tr-rep-1395",
                    status="answered",
                    steps=[
                        dict(iteration=1,agent="orchestrator",tool="get_data_capabilities",query_summary="near/1",ok=True,summary="阈值 0.4",elapsed_ms=1.1,sources=["manifest.json"],error=None)
                    ],
                    evidence=saved_report["evidence"],
                )
            else:
                return route.abort()
            route.fulfill(json=data)

        p.route("https://board.test/api/**",respond)
        self.serve_test_files()
        p.goto("https://board.test/index.html#/forecast")
        p.locator(".geo").wait_for()

        # 1. Open Masthead-Docked Workbench: header stays visible (92px), no .shade overlay, right report pane is collapsed (0px)!
        p.click("header .ai")
        wb=p.locator("aside.chat.workbench")
        wb.wait_for()
        self.assertIn("active", p.locator("header .ai").get_attribute("class") or "")
        self.assertEqual(p.locator(".shade").count(), 0)
        wb_box=wb.bounding_box()
        header_box=p.locator("header").bounding_box()
        self.assertAlmostEqual(header_box["height"], 92, delta=1.5)
        self.assertAlmostEqual(wb_box["y"], 92, delta=1.5)
        self.assertNotIn("report-open", wb.get_attribute("class") or "")
        self.assertEqual(p.locator(".wb-report-pane").bounding_box()["width"], 0)

        # Clicking header .ai toggles back to map; clicking top nav tab also closes workbench
        p.click("header .ai")
        wb.wait_for(state="hidden")
        p.click("header .ai")
        wb.wait_for()
        p.click('header nav a[href="#/forecast"]')
        wb.wait_for(state="hidden")
        p.click("header .ai")
        wb.wait_for()

        # 2. Left SessionSidebar: collapsible 268px <-> 48px, grouped sessions, inline rename, pin, delete
        sidebar=p.locator(".wb-sidebar")
        sidebar.locator(".wb-session-item").first.wait_for()
        self.assertAlmostEqual(sidebar.bounding_box()["width"], 268, delta=2)
        p.get_by_role("button", name="收起历史会话栏").click()
        p.wait_for_timeout(320)
        self.assertAlmostEqual(sidebar.bounding_box()["width"], 48, delta=2)
        p.get_by_role("button", name="展开历史会话栏").click()
        p.wait_for_timeout(320)
        self.assertAlmostEqual(sidebar.bounding_box()["width"], 268, delta=2)

        # Rename, pin toggle, and delete on historical session
        p.get_by_role("button", name="重命名 6月10日历史落雷排查").click()
        rename_inp=p.locator(".wb-rename-input")
        rename_inp.fill("6月10日北部走廊排查")
        rename_inp.press("Enter")
        p.get_by_text("6月10日北部走廊排查").wait_for()
        self.assertEqual(patch_calls[0], ("sess-old", {"title": "6月10日北部走廊排查"}))

        p.get_by_role("button", name="置顶 6月10日北部走廊排查").click()
        p.wait_for_function("() => document.querySelectorAll('[data-group=\"pinned\"] .wb-session-item').length === 2")
        self.assertEqual(patch_calls[1], ("sess-old", {"pinned": True}))

        p.get_by_role("button", name="删除 6月10日北部走廊排查").click()
        p.wait_for_function("() => document.querySelectorAll('.wb-session-item').length === 1")
        self.assertEqual(delete_calls, ["sess-old"])

        # 3. Click historical session -> hydrates Gemini dialogue (right user bubble, left AI row, default-collapsed thinking card, detached Report File Card, zero <pre> dump in chat!)
        p.locator('.wb-session-item[data-session-id="sess-pinned"] .wb-session-select').click()
        turn=p.locator("article.thread-turn").first
        turn.wait_for()
        self.assertEqual(p.locator("article").count(), 1)
        self.assertNotIn("THREAD -", turn.inner_text())
        q_box=turn.locator(".user-row .question").bounding_box()
        a_box=turn.locator(".ai-row .answer").bounding_box()
        self.assertGreater(q_box["x"], a_box["x"])
        self.assertEqual(turn.locator("pre").count(), 0)
        self.assertIn("雷电风险预警报告", turn.locator(".report-file-card").inner_text())

        # Smart-collapse Gemini thinking card: defaults to collapsed after completion, expands on click
        toggle_btn=turn.locator(".thinking-toggle")
        self.assertEqual(toggle_btn.get_attribute("aria-expanded"), "false")
        self.assertEqual(turn.locator(".node-dataset").count(), 0)
        toggle_btn.click()
        self.assertEqual(toggle_btn.get_attribute("aria-expanded"), "true")
        self.assertIn("Using", turn.inner_text())
        self.assertIn("predictions/near", turn.inner_text())
        self.assertIn("🤝 跨智能体单向协查", turn.inner_text())
        toggle_btn.click()
        self.assertEqual(toggle_btn.get_attribute("aria-expanded"), "false")

        # Click detached Report File Card -> slides open right ReportPreviewPane (~820px)
        turn.get_by_role("button", name="在右侧预览报告").click()
        p.wait_for_timeout(320)
        self.assertIn("report-open", wb.get_attribute("class") or "")
        self.assertAlmostEqual(p.locator(".wb-report-pane").bounding_box()["width"], 820, delta=3)
        self.assertIn("红", p.locator(".wb-report-pane .risk-pill.risk-red").first.inner_text())

        # Switch to Markdown 源码 tab and back to 公文排版 tab
        p.get_by_role("tab", name="Markdown 源码").click()
        self.assertIn("# 雷电风险预警报告", p.locator(".report-source-pre").inner_text())
        p.get_by_role("tab", name="公文排版").click()

        # Close right preview pane -> collapses back to 0px, top anchor bar keeps 打开报告预览舱 button
        p.get_by_role("button", name="收起预览舱").click()
        p.wait_for_timeout(320)
        self.assertEqual(p.locator(".wb-report-pane").bounding_box()["width"], 0)
        p.get_by_role("button", name="打开报告预览舱").click()
        p.wait_for_timeout(320)
        self.assertAlmostEqual(p.locator(".wb-report-pane").bounding_box()["width"], 820, delta=3)

        # 4. Start new session -> right pane collapses to 0px; click 生成当前报告 -> auto-slides open & streams 5 chapters via POST /api/reports/stream!
        p.get_by_role("button", name="新会话").click()
        p.wait_for_timeout(320)
        self.assertEqual(p.locator(".wb-report-pane").bounding_box()["width"], 0)
        self.assertEqual(p.locator("article").count(), 0)

        p.evaluate("""() => {
            const origFetch = window.fetch.bind(window);
            window.fetch = (input, init) => {
                const url = typeof input === 'string' ? input : input.url;
                if (url.includes('/api/reports/stream')) {
                    const enc = new TextEncoder();
                    const stream = new ReadableStream({
                        start(ctrl) {
                            window.__pushReportSse = (txt) => ctrl.enqueue(enc.encode(txt));
                            window.__closeReportSse = () => ctrl.close();
                        }
                    });
                    return Promise.resolve(new Response(stream, {
                        status: 200,
                        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
                    }));
                }
                return origFetch(input, init);
            };
        }""")
        p.get_by_role("button", name="生成当前报告").click()
        p.wait_for_function("() => !!window.__pushReportSse")
        p.wait_for_timeout(320)
        self.assertIn("report-open", wb.get_attribute("class") or "")
        self.assertAlmostEqual(p.locator(".wb-report-pane").bounding_box()["width"], 820, delta=3)

        p.evaluate("""(frames) => {
            for (const [ev, data] of frames) {
                window.__pushReportSse('event: ' + ev + '\\ndata: ' + JSON.stringify(data) + '\\n\\n');
            }
        }""", [
            ["report_meta", {"version":"test","model_version":"m-near-v1","frame_id":1395,"frame_time":"2026-06-15T12:45:00","product":"near","head":1,"top_n":5}],
            ["report_chunk", {"section":"概况","index":1,"total":5,"delta":"# 雷电风险预警报告\n\n## 一、概况\n\n起报 2026-06-15T12:45:00 [E1]\n\n"}],
            ["report_chunk", {"section":"重点线路","index":3,"total":5,"delta":"## 三、重点线路\n\n| 名次 | 线路 | 等级 |\n|---:|---|---|\n| 1 | FDR-05 | 红 |\n\n"}],
        ])
        stream_pill=p.locator(".rp-stream-pill")
        stream_pill.wait_for()
        self.assertIn("第 3/5 章 重点线路", stream_pill.inner_text())
        self.assertIn("FDR-05", p.locator(".wb-report-pane .md-table").inner_text())

        p.evaluate("""(finalRep) => {
            window.__pushReportSse('event: done\\ndata: ' + JSON.stringify(finalRep) + '\\n\\n');
            window.__closeReportSse();
        }""", saved_report)
        stream_pill.wait_for(state="hidden")
        p.locator(".wb-report-pane").get_by_text("查看报告证据与轨迹").wait_for()
        p.locator('.wb-report-pane button.cite-pill[data-cite="E1"]').first.click()
        p.locator('.wb-report-pane details.source-detail.is-highlighted[data-evidence-id="E1"]').wait_for()


if __name__=="__main__":
    unittest.main()
