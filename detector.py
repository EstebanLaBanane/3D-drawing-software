"""Camera entry point using robust tracking and the shared drawing coordinator."""
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np

from Hand import Finger
from Interactible import Interactible, Menu
from hand_robustness.tracker import HandTracker
from hand_robustness.gestures import Gesture
from extensions.application.coordinator import Coordinator
from extensions.integration.rgbd_adapter import reconstruct
from extensions.presentation.spatial_renderer import drawing_layer, composite, depth_gauge
from extensions.contracts import AppCommand, CommandKind
# [3D-EXT: OM-01, UI-01] Раньше готовый RGB-D источник можно было только внедрить
# из Python, а команды не имели элементов управления. Подключаем отдельные CLI/UI
# адаптеры; захват, распознавание и единственный цикл остаются здесь, SDK ленивый.
from extensions.presentation.ui.controls import Controls
from extensions.integration.launch import parse_options, open_source
# [3D-EXT: AH-04, SV-05] Раньше пространственный ластик был заглушкой. Отдельная
# выборка проверяет видимость; координатор по-прежнему единственный владелец правок.
from extensions.application.visible_selection import visible_ids


def print_name(name: str):
    print(f"My name is {name} !")


def tracked_observations(hands, mode, depth=None, calibration=None):
    """Use measured tracks for edits; retained tracks are display-only.

    PEACE retains the existing two-finger eraser convention. PINCH and UNKNOWN
    lift the pen. Relative landmark Z is used only for gesture shape, never mm.
    """
    labels = {Gesture.POINT: 'Pointing', Gesture.PEACE: 'Erase',
              Gesture.OPEN: 'Open Palm', Gesture.FIST: 'Fist'}
    observations = {}
    # Prefer measured tracks and avoid overwriting one hand with a duplicate label.
    for hand in sorted(hands, key=lambda h: (h.held, h.id)):
        if hand.held or hand.label in observations:
            continue
        geometry = (hand.landmarks[:, :2].copy() if mode == '2D' else
                    reconstruct(hand.landmarks[:, :2], depth, calibration))
        observations[hand.label] = (labels.get(hand.gesture, 'Undetermined'),
                                    hand.gesture == Gesture.OPEN, geometry)
    return observations


def main_loop(rgbd_source=None, initial_mode='2D', frame_limit=None, display=True):
    # [3D-EXT: RG-07] Capture and model initialization used to run at import time.
    # Initialize inside the entry point so tests can import adapters without a camera;
    # retain the webcam defaults and release every initialized resource on failure.
    cap = tracker = None
    app = Coordinator(depth_available=rgbd_source is not None)
    # [3D-EXT: OM-03, OM-05] Раньше всегда начинали в 2D. Начальный режим теперь
    # проходит обычный контракт команд; вызов main_loop() по-прежнему запускает 2D.
    app.submit(AppCommand(CommandKind.SET_MODE, initial_mode))
    controls = Controls(app.submit)
    processed = 0; started = time.monotonic()
    try:
        if rgbd_source is None:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 840)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # [3D-EXT: RG-02, PAL-01] Replace the motion-outlier buffer and ratio classifier
        # with the supplied per-track One Euro, angle/hysteresis and 4-frame debounce.
        # Raw geometry stays unmirrored; handedness is corrected by the tracker.
        tracker = HandTracker(mirrored_input=False, backend='tasks',
                              model_path=str(Path(__file__).with_name('hand_landmarker.task')))
        menu = Menu(interactibles=[
            Interactible(name='Yellow Rectangle', points=np.array([[10,10],[100,10],[100,75],[10,75]]),
                         action=print_name, fill_color=(0,255,255), hover_color=(0,130,130)),
            Interactible(name='Green Rectangle', points=np.array([[10,110],[100,110],[100,185],[10,185]]),
                         action=print_name, fill_color=(0,255,0), hover_color=(0,130,0))])
        last_shape = None
        # [3D-EXT: UI-01, FIL-01] Старые два прямоугольника и их callback сохранены.
        # Новая панель отправляет команды, не меняя хранилище; headless нужен для
        # проверки реальной камеры без второго цикла и без окон на рабочем столе.
        if display:
            cv2.namedWindow('Camera Feed')
            cv2.setMouseCallback('Camera Feed', controls.mouse)
        while True:
            depth = calibration = None
            if rgbd_source is None:
                ret, frame = cap.read()
            else:
                data = rgbd_source.read()
                ret = data is not None
                if ret:
                    frame, depth, calibration = data
            if not ret:
                app.camera_available = False
                print('Camera frame unavailable')
                break
            timestamp = time.monotonic()
            skip_edits = app.commands()
            if app.quit:
                break
            h, w = frame.shape[:2]
            # A change in acquisition geometry invalidates pixel filter state.
            if last_shape is not None and last_shape != (h,w):
                app.finish()
                tracker.reset_tracking()
                skip_edits = True
            last_shape = (h,w)
            hands = tracker.process(frame, timestamp)
            observations = tracked_observations(hands, app.mode, depth, calibration)
            right = next((hand for hand in hands if hand.label == 'Right' and not hand.held), None)
            held_right = right is None and any(hand.label == 'Right' and hand.held for hand in hands)
            finger = None
            if right is not None and right.gesture == Gesture.POINT:
                x,y = right.index_tip
                finger = Finger('index', [], SimpleNamespace(x=x/w,y=y/h))

            # [3D-EXT: UI-01] Preserve the teammates' original menu and hover semantics.
            # No new controls are rendered or activated; only current samples hit-test.
            frame = menu.draw_interactibles(frame)
            menu.check_interactions(finger=finger, frame=frame)
            pointer = None if finger is None else finger.get_tip_pos(h,w)
            captured = pointer is not None and any(
                item.min_x <= pointer[0] <= item.max_x and item.min_y <= pointer[1] <= item.max_y
                for item in menu.interactibles)
            # [3D-EXT: UI-01, RG-05] Панель находится в координатах зеркального
            # экрана; преобразуем только указатель, физические XYZ не зеркалим.
            # Команда режима потребляется координатором с пропуском редактирования.
            controls.layout(w, h)
            captured = controls.pointer(None if pointer is None else (w-1-pointer[0], pointer[1]), timestamp) or captured
            # [3D-EXT: RG-06] Раньше UI-команды потреблялись внутри step, поэтому
            # внешний ластик не видел запрета правок. Применяем их до шага и
            # передаём общий skip обоим путям, сохраняя приоритет Undo/режима.
            skip_edits = app.commands() or skip_edits
            was_transforming = app.session is not None
            app.step(observations, timestamp, captured, skip=skip_edits,
                     preconfirmed=True, held_right=held_right)
            # [3D-EXT: AH-04, RG-06] В 2D ластик работает в прежнем step. Для 3D
            # выбираем только текущие видимые пиксели под двумя пальцами; после
            # команды режима/Undo и на кадре завершения трансформации правок нет.
            if (app.mode == '3D' and not captured and not skip_edits and not was_transforming and
                    not app.queue and right is not None and right.gesture == Gesture.PEACE and
                    app.session is None and not app.suppressed and
                    np.isfinite(reconstruct([right.index_tip], depth, calibration)).all()):
                erase_ids, erase_positions, _ = app.arrays()
                app.erase_visible(visible_ids(erase_ids, erase_positions, calibration, depth, right.index_tip))
            if app.quit:
                break
            ids, positions, colors = app.arrays()
            paths = app.store.stroke_paths(ids) if app.mode == '2D' else None
            frame = composite(frame,drawing_layer(frame.shape,positions,colors,calibration,depth,paths))
            # Retained tracks avoid skeleton flicker, but never feed edits/transforms.
            for hand in hands:
                color = (0,180,255) if hand.held else ((0,0,255) if hand.label == 'Right' else (255,0,0))
                for x,y in hand.landmarks[:,:2]:
                    if 0 <= x < w and 0 <= y < h:
                        cv2.circle(frame,(int(x),int(y)),5,color,-1)
            frame = cv2.flip(frame,1)
            if app.session is not None:
                cv2.rectangle(frame,(1,1),(w-2,h-2),(0,255,0),3)
            if app.mode == '3D':
                # [3D-EXT: OM-05] UI мог сменить режим в этом кадре; обновляем
                # только данные индикатора, чтобы не принять пиксельные XY за XYZ.
                observations = tracked_observations(hands, app.mode, depth, calibration)
                hand = observations.get('Right')
                depth_gauge(frame,positions,depth,None if hand is None else hand[2][8])
            # [3D-EXT: FIL-01, UI-01, RG-07] Раньше были только q/z. Добавлена
            # видимая панель режимов/фильтров и диагностики, мышь/hover и клавиши.
            # Итоговое зеркало остаётся единственным; текст рисуется после него.
            controls.draw(frame, app.get_ui_state())
            processed += 1
            if display:
                cv2.imshow('Camera Feed',frame)
                controls.key(cv2.waitKey(1) & 0xFF, app.get_ui_state())
                if cv2.getWindowProperty('Camera Feed', cv2.WND_PROP_VISIBLE) < 1: break
            if frame_limit is not None and processed >= frame_limit: break
    finally:
        app.finish()
        if cap is not None:
            cap.release()
        if rgbd_source is not None:
            rgbd_source.release()
        if tracker is not None:
            tracker.close()
        # [3D-EXT: RG-07] В обычном запуске закрываем окна как раньше; проверка
        # без интерфейса не требует работающего графического окружения.
        if display: cv2.destroyAllWindows()
    return {'frames': processed, 'elapsed_s': time.monotonic()-started, 'mode': app.mode}


if __name__ == '__main__':
    # [3D-EXT: OM-01, OM-03, RG-07] Прежде запуск всегда открывал webcam 0.
    # CLI создаёт Astra-адаптер и выбирает 3D; auto сохраняет webcam при отсутствии
    # SDK, а явный запрос Astra выводит причину ошибки вместо молчаливого 2D.
    options = parse_options()
    try:
        source, mode = open_source(options)
        print(main_loop(source, mode, options.frames, not options.headless))
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(f'Camera/application error: {error}')
