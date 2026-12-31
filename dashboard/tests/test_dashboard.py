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
        p.route("https://board.test/local/snapshot.js",lambda r: r.fulfill(path=ROOT/"local/snapshot.js"))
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


if __name__=="__main__":
    unittest.main()
