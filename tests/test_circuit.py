"""Wiring: components, pins, wires and their checks, on the modules of a line-following robot."""

import copy
import json

import pytest

from ingeniforge.mcp_server.files import FileTools
from ingeniforge.mcp_server.tools import CadToolbox

SRC = {"source": "datasheet"}
IO = {"role": "io", "volts": 5, "high_from": 3, "max_current": 20}
DIGITAL = {**IO, "can": ["digital_in", "digital_out"]}
PWM = {**IO, "can": ["digital_in", "digital_out", "pwm"]}
ANALOG = {"role": "io", "volts": 5, "can": ["analog_in"]}
IN = {"role": "input", "volts": [0, 5.75], "high_from": 2, "needs": "pwm"}
OUT = {"role": "power_out", "from": "VM", "max_current": 1500}
GND = {"role": "ground"}
PARTS = {
    "battery": {**SRC, "battery": {"chemistry": "alkaline", "capacity": 2000}, "pins": {
        "+": {"role": "power_out", "volts": [4, 6], "max_current": 3000}, "-": GND}},
    "switch": {**SRC, "through": [["1", "2"]], "pins": {
        "1": {"role": "passive", "max_current": 3000},
        "2": {"role": "passive", "max_current": 3000}}},
    "regulator": {**SRC, "pins": {
        "VIN": {"role": "power_in", "volts": [2, 16]}, "GND": GND,
        "VOUT": {"role": "power_out", "volts": 5, "from": "VIN", "efficiency": 0.8,
                 "max_current": 1500}}},
    "nano": {**SRC, "pins": {
        "5V": {"role": "power_in", "volts": [4.5, 5.5], "draws": 20, "optional": True},
        "VIN": {"role": "power_in", "volts": [7, 12], "draws": 20, "optional": True},
        "GND": GND, "D4": DIGITAL, "D5": PWM, "D6": PWM, "D9": PWM, "D10": PWM, "A0": ANALOG}},
    "driver": {**SRC, "pins": {
        "VM": {"role": "power_in", "volts": [2.7, 10.8], "draws": 2}, "GND": GND,
        "AIN1": IN, "AIN2": IN, "BIN1": IN, "BIN2": IN,
        "AOUT1": OUT, "AOUT2": OUT, "BOUT1": OUT, "BOUT2": OUT}},
    "motor_left": {**SRC, "pins": {
        "1": {"role": "load", "volts": [3, 6], "draws": 150, "peak": 1200}, "2": {"role": "load"}}},
    "motor_right": {"like": "motor_left"},
    "sensor": {**SRC, "pins": {
        "VCC": {"role": "power_in", "volts": [3.3, 5], "draws": 100}, "GND": GND,
        "OUT": {"role": "output", "volts": [0, 5]}}},
}  # fmt: skip
WIRES = [
    "battery.+ switch.1", "switch.2 driver.VM", "switch.2 regulator.VIN",
    "battery.- driver.GND", "battery.- regulator.GND", "regulator.GND nano.GND",
    "regulator.VOUT nano.5V", "regulator.VOUT sensor.VCC", "regulator.GND sensor.GND",
    "sensor.OUT nano.A0", "nano.D5 driver.AIN1", "nano.D6 driver.AIN2",
    "nano.D9 driver.BIN1", "nano.D10 driver.BIN2", "driver.AOUT1 motor_left.1",
    "driver.AOUT2 motor_left.2", "driver.BOUT1 motor_right.1", "driver.BOUT2 motor_right.2",
]  # fmt: skip


def toolbox(tmp_path):
    return CadToolbox(workdir=tmp_path, named=True, assembly=True, relations=True, electronics=True)


def wires(*pairs):
    return [dict(zip(("from", "to"), p.split(), strict=True)) for p in pairs]


@pytest.fixture
def robot(tmp_path):
    tb = toolbox(tmp_path)
    ok(tb, "set_circuit", set=copy.deepcopy(PARTS))
    ok(tb, "connect_pins", add=wires(*WIRES))
    return tb


def ok(tb, tool, **args):
    out = tb.call(tool, args)
    assert out["ok"], out
    return out


def check(tb):
    out = ok(tb, "check_circuit")
    for text in (*out["errors"], *out["to_check"], *out["remarks"]):
        assert text.fr and text.fr != text and not set("{}") & set(text.fr), text  # for the user
    return out


def rewire(tb, old, *new):
    ok(tb, "connect_pins", remove=[old.split()], **({"add": wires(*new)} if new else {}))


def set_pin(tb, part, pin, **values):
    ok(tb, "set_circuit", set={part: {"pins": {pin: values}}})


def told(lines, *words):
    return any(all(w in line for w in words) for line in lines)


def test_the_robot_is_correct(robot):
    out = check(robot)
    assert (out["errors"], out["to_check"]) == ([], [])
    assert out["result"] == "no error found" and "Not verified" in out["never_verified"]
    amps = out["currents_mA"]
    assert amps["driver.AOUT1"]["draws"] + amps["driver.AOUT2"]["draws"] == 150
    assert amps["regulator.VOUT"]["draws"] == 120
    # 2 driver + 2 x 150 motors + 120 mA at 5 V from 4 V with an efficiency of 0.8
    assert amps["battery.+"]["draws"] == round(2 + 300 + 120 * 5 / 4 / 0.8)
    assert amps["battery.+"]["at_worst"] == round(2 + 2400 + 120 * 5 / 4 / 0.8)
    assert out["battery_life"]["battery"]["hours"] == round(2000 / 489.5, 1)
    assert out["free_pins"]["nano"] == {
        "digital_in": ["D4"], "digital_out": ["D4"], "pwm": [], "analog_in": []}  # fmt: skip


def test_four_cells_are_too_low_for_vin(robot):
    rewire(robot, "regulator.VOUT nano.5V", "switch.2 nano.VIN")
    assert told(check(robot)["errors"], "too low", "nano.VIN", "4 to 6 V", "7 to 12 V")


def test_voltage_too_high(robot):
    rewire(robot, "regulator.VOUT nano.5V", "switch.2 nano.5V")
    assert told(check(robot)["errors"], "too high", "nano.5V")


@pytest.mark.parametrize(
    "add, words",
    [
        ("battery.+ nano.GND", ["Short circuit", "battery.+"]),
        ("regulator.VOUT switch.1", ["Several supplies"]),
        ("battery.- regulator.VOUT", ["Short circuit", "regulator.VOUT"]),
    ],
)
def test_dangerous_wires(robot, add, words):
    ok(robot, "connect_pins", add=wires(add))
    assert told(check(robot)["errors"], *words)


def test_reversed_polarity(robot):
    rewire(robot, "switch.2 regulator.VIN", "switch.2 regulator.GND")
    assert told(check(robot)["errors"], "Short circuit")


def test_forgotten_wires(robot):
    rewire(robot, "battery.- driver.GND")
    rewire(robot, "switch.2 driver.VM")
    rewire(robot, "nano.D5 driver.AIN1")
    out = check(robot)
    assert told(out["errors"], "driver", "ground", "no wire")
    assert told(out["errors"], "driver.VM", "no wire")
    assert told(out["errors"], "No common ground", "driver", "nano")
    assert told(out["remarks"], "driver.AIN1", "not defined")


def test_function_of_the_pins(robot):
    rewire(robot, "nano.D5 driver.AIN1", "nano.D4 driver.AIN1")
    assert told(check(robot)["errors"], "driver.AIN1", "pwm", "nano.D4", "nano.D5")


def test_signal_levels(robot):
    set_pin(robot, "nano", "A0", volts=3.3)
    assert told(check(robot)["errors"], "Signal too high", "sensor.OUT", "nano.A0")
    set_pin(robot, "nano", "A0", volts=5)
    set_pin(robot, "driver", "AIN1", high_from=5.5)
    assert told(check(robot)["errors"], "Signal too low", "driver.AIN1")


def test_currents(robot):
    set_pin(robot, "motor_left", "1", peak=2000)
    assert told(check(robot)["remarks"], "At worst", "driver.AOUT1", "2000")
    set_pin(robot, "regulator", "VOUT", max_current=100)
    assert told(check(robot)["errors"], "Too much current", "regulator.VOUT", "120")
    set_pin(robot, "switch", "1", max_current=300)
    assert told(check(robot)["errors"], "switch", "normal use", "300")


def test_a_motor_on_a_pin_of_the_microcontroller(robot):
    rewire(robot, "driver.AOUT1 motor_left.1", "nano.D4 motor_left.1")
    rewire(robot, "driver.AOUT2 motor_left.2", "battery.- motor_left.2")
    assert told(check(robot)["errors"], "Too much current", "nano.D4", "150")


def test_a_wire_too_thin(robot):
    ok(robot, "connect_pins", add=[{**wires("battery.+ switch.1")[0], "max_current": 300}])
    assert len(robot._circuit["wires"]) == len(WIRES)
    assert told(check(robot)["errors"], "wire battery.+ - switch.1", "300")


@pytest.mark.parametrize(
    "part, pin, key, words",
    [
        ("sensor", "VCC", "draws", ["Current", "sensor.VCC"]),
        ("sensor", "VCC", "volts", ["Voltage", "sensor.VCC"]),
        ("driver", "AIN1", "volts", ["Signal level", "driver.AIN1"]),
        ("driver", "AOUT1", "max_current", ["driver.AOUT1", "max_current"]),
        ("nano", "D5", "can", ["pwm", "nano.D5"]),
    ],
)
def test_a_missing_value_is_never_correct(tmp_path, part, pin, key, words):
    parts = copy.deepcopy(PARTS)
    del parts[part]["pins"][pin][key]
    tb = toolbox(tmp_path)
    ok(tb, "set_circuit", set=parts)
    ok(tb, "connect_pins", add=wires(*WIRES))
    out = check(tb)
    assert out["result"] == "incomplete" and told(out["to_check"], *words), out


def test_guesses_sources_and_lithium(robot):
    set_pin(robot, "nano", "D5", estimated=True)
    ok(robot, "set_circuit", set={"sensor": {"source": None},
                                  "battery": {"battery": {"chemistry": "LiPo"}}})  # fmt: skip
    out = check(robot)
    assert told(out["to_check"], "Estimated", "nano.D5") and told(
        out["to_check"], "sensor", "source"
    )
    assert told(out["remarks"], "lithium", "fire")


LED = {
    "nano": PARTS["nano"],
    "led": {**SRC, "pins": {"A": {"role": "load", "volts": 2, "draws": 15}, "K": {"role": "load"}}},
    "r": {**SRC, "ohms": 220, "pins": {"1": {"role": "passive"}, "2": {"role": "passive"}}},
}


@pytest.mark.parametrize(
    "links",
    [
        ["nano.D4 r.1", "r.2 led.A", "led.K nano.GND"],
        ["nano.D4 led.A", "led.K r.1", "r.2 nano.GND"],
    ],
)
def test_a_led_and_its_resistor(tmp_path, links):
    tb = toolbox(tmp_path)
    ok(tb, "set_circuit", set=copy.deepcopy(LED))
    ok(tb, "connect_pins", add=wires(*links))
    out = check(tb)
    assert (out["errors"], out["to_check"]) == ([], [])
    assert out["currents_mA"]["nano.D4"]["draws"] == 15
    ok(tb, "set_circuit", set={"r": {"ohms": 47}})
    assert told(check(tb)["errors"], "Too much current in led", "At least 200 ohms")


def test_a_led_without_resistor(tmp_path):
    tb = toolbox(tmp_path)
    ok(tb, "set_circuit", set={k: copy.deepcopy(LED[k]) for k in ("nano", "led")})
    ok(tb, "connect_pins", add=wires("nano.D4 led.A", "led.K nano.GND"))
    assert told(check(tb)["errors"], "too high", "led.A")


def test_a_resistor_on_a_signal_is_not_verified(robot):
    ok(robot, "set_circuit", set={"r": copy.deepcopy(LED["r"])})
    ok(robot, "connect_pins", add=wires("r.1 nano.D4", "r.2 regulator.VOUT"))
    out = check(robot)
    assert out["errors"] == [] and told(out["to_check"], "r:", "resistor")


def test_both_ends_of_a_motor_together(robot):
    rewire(robot, "driver.AOUT2 motor_left.2", "driver.AOUT1 motor_left.2")
    assert told(check(robot)["errors"], "ends of motor_left")


def test_a_thin_wire_on_either_end_of_a_motor(robot):
    for end in ("driver.AOUT1 motor_left.1", "driver.AOUT2 motor_left.2"):
        ok(robot, "connect_pins", add=[{**wires(end)[0], "max_current": 100}])
    errors = check(robot)["errors"]
    assert told(errors, "motor_left.1", "150") and told(errors, "motor_left.2", "150")


def test_mains_is_refused(robot):
    set_pin(robot, "battery", "+", volts=230)
    assert told(check(robot)["errors"], "230 V", "dangerous")


def test_refusals_change_nothing(robot):
    before = copy.deepcopy(robot._circuit)
    for tool, args in [
        ("connect_pins", {"add": wires("nano.D4 driver.STBY")}),
        ("connect_pins", {"add": wires("nano.D4 nano.D4")}),
        ("connect_pins", {"add": wires("nano.D4 fan.1")}),
        ("connect_pins", {"remove": [["nano.D4", "driver.AIN1"]]}),
        ("connect_pins", {}),
        ("set_circuit", {"set": {"Nano": {}}}),
        ("set_circuit", {"set": {"nano": {"pins": {"D5": None}}}}),  # it has a wire
        ("set_circuit", {"set": {"fan": {"pins": {"1": {"draws": 3}}}}}),
        ("set_circuit", {"set": {"fan": {"like": "motor_right"}}}),
        ("set_circuit", {"set": {"nano": {"material": "nothing"}}}),
        ("set_circuit", {"set": {"nano": {"instance": "nothing"}}}),
        ("set_circuit", {"set": {"motor_left": None}}),  # motor_right is like it
    ]:
        out = robot.call(tool, args)
        assert not out["ok"], (tool, args)
        assert robot._circuit == before


def test_removing_a_component_removes_its_wires(robot):
    out = ok(robot, "set_circuit", set={"sensor": None})
    assert len(out["wires_removed"]) == 3 and "sensor" not in out["components"]


def test_saved_and_loaded(robot, tmp_path):
    files = FileTools(robot, tmp_path / "out")
    ok(robot, "save_model", name="wired")
    files.autosave()
    tb = toolbox(tmp_path)
    FileTools(tb, tmp_path / "out")
    ok(tb, "load_model", name="wired")
    assert tb._circuit == robot._circuit and check(tb)["errors"] == []
    path = next((tmp_path / "out").rglob("wired.json"))
    data = json.loads(path.read_text())
    data["circuit"]["wires"][0]["to"] = "nowhere.1"
    path.with_name("broken.json").write_text(json.dumps(data))
    assert not tb.call("load_model", {"name": "broken", "replace": True})["ok"]


def test_the_tools_are_optional(tmp_path):
    tb = CadToolbox(workdir=tmp_path, named=True, assembly=True, relations=True)
    assert not tb.call("check_circuit", {})["ok"]
