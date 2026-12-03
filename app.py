from fractions import Fraction
import time
import streamlit as st

# --- 1. LỚP ĐỐI TƯỢNG VẬT PHẨM (ITEM) ---


class Item:

  def __init__(self, weight, value, item_id=None):
    try:
      self.weight = Fraction(str(weight))
      self.value = Fraction(str(value))
    except Exception:
      self.weight = Fraction(1)
      self.value = Fraction(0)

    self.density = (
        self.value / self.weight if self.weight > 0 else Fraction(0)
    )
    self.id = item_id
    self.group_type = "medium"

  def __repr__(self):
    return f"Item(id={self.id}, W={float(self.weight)}, V={float(self.value)}, D={float(self.density):.2f})"


# --- 2. THUẬT TOÁN NHÁNH CẬN (BRANCH AND BOUND) ---


class KnapsackBranchAndBound:

  def __init__(self, items, capacity, initial_best_val, initial_best_sol):
    self.items = sorted(items, key=lambda x: x.density, reverse=True)
    self.capacity = Fraction(str(capacity))
    self.best_value = Fraction(str(initial_best_val))
    self.best_solution = list(initial_best_sol) if initial_best_sol else []

  def upper_bound(self, idx, current_weight, current_value):
    rem_cap = self.capacity - current_weight
    bound = current_value
    i = idx
    while i < len(self.items) and self.items[i].weight <= rem_cap:
      rem_cap -= self.items[i].weight
      bound += self.items[i].value
      i += 1
    if i < len(self.items) and self.items[i].weight > 0:
      bound += self.items[i].value * (rem_cap / self.items[i].weight)
    return bound

  def solve(self):
    def backtrack(idx, cur_w, cur_v, cur_items):
      if cur_v > self.best_value:
        self.best_value = cur_v
        self.best_solution = list(cur_items)
      if idx >= len(self.items):
        return
      if self.upper_bound(idx, cur_w, cur_v) <= self.best_value:
        return

      item = self.items[idx]
      if cur_w + item.weight <= self.capacity:
        cur_items.append(item)
        backtrack(
            idx + 1, cur_w + item.weight, cur_v + item.value, cur_items
        )
        cur_items.pop()
      backtrack(idx + 1, cur_w, cur_v, cur_items)

    backtrack(0, Fraction(0), Fraction(0), [])
    return self.best_value, self.best_solution


# --- 3. KHUNG ĐA CHIẾN LƯỢC MAPA ---


class AdvancedKnapsackSolver:

  def __init__(self, items_data, capacity):
    self.capacity = Fraction(str(capacity))
    self.waiting_list = [Item(w, v, i) for i, (w, v) in enumerate(items_data)]
    self.knapsack = []
    self.configurations = []

  def check_stop_condition(self):
    if not self.waiting_list:
      return True
    min_w = min(item.weight for item in self.waiting_list)
    current_w = sum(item.weight for item in self.knapsack)
    remaining = self.capacity - current_w
    return remaining < min_w

  def record_configuration(self):
    total_v = sum(i.value for i in self.knapsack)
    total_w = sum(i.weight for i in self.knapsack)
    config_ids = sorted([i.id for i in self.knapsack])
    if not any(
        sorted([i.id for i in c[2]]) == config_ids for c in self.configurations
    ):
      self.configurations.append((total_v, total_w, list(self.knapsack)))

  def _build_challenge_group_skip_overweight(self, pool, target_weight):
    best_group, best_val = [], Fraction(0)
    first_group_weights_count = None
    current_pool = list(pool)
    while current_pool:
      group, group_w, group_val = [], Fraction(0), Fraction(0)
      skipped_index = -1
      for idx, item in enumerate(current_pool):
        if item.weight <= target_weight:
          if group_w + item.weight <= target_weight:
            group.append(item)
            group_w += item.weight
            group_val += item.value
          else:
            if skipped_index == -1:
              skipped_index = idx
        else:
          if skipped_index == -1:
            skipped_index = idx

      if group_val > best_val:
        best_val = group_val
        best_group = list(group)

      current_weights_count = len(set(i.weight for i in group))
      if first_group_weights_count is None:
        first_group_weights_count = current_weights_count

      if skipped_index == -1 or current_weights_count < first_group_weights_count:
        break
      current_pool = current_pool[skipped_index + 1 :]
    return best_group, best_val

  def run(self):
    if not self.waiting_list:
      return Fraction(0), Fraction(0), []

    sorted_by_w = sorted(self.waiting_list, key=lambda x: x.weight)
    n = len(sorted_by_w)
    if n == 1:
      group_small = sorted_by_w
      group_med, group_large = [], []
    elif n == 2:
      group_small = [sorted_by_w[0]]
      group_med = [sorted_by_w[1]]
      group_large = []
    else:
      third = n // 3
      group_small = sorted_by_w[:third]
      group_med = sorted_by_w[third : 2 * third]
      group_large = sorted_by_w[2 * third :]

    for item in group_small:
      item.group_type = "small"
    for item in group_med:
      item.group_type = "medium"
    for item in group_large:
      item.group_type = "large"

    for group in [group_small, group_med, group_large]:
      if group and sum(i.weight for i in group) < self.capacity:
        self.configurations.append(
            (
                sum(i.value for i in group),
                sum(i.weight for i in group),
                list(group),
            )
        )

    avg_v = (
        sum(item.value for item in self.waiting_list) / len(self.waiting_list)
        if self.waiting_list
        else Fraction(0)
    )
    priority_set = [i for i in self.waiting_list if i.value >= avg_v]
    non_priority = [i for i in self.waiting_list if i.value < avg_v]
    self.knapsack = list(priority_set)
    self.waiting_list = list(non_priority)

    current_w = sum(item.weight for item in self.knapsack)
    if current_w < self.capacity and not self.check_stop_condition():
      return self.step_10()
    elif current_w == self.capacity or self.check_stop_condition():
      self.record_configuration()
      return self.step_13()
    else:
      return self.step_9()

  def step_9(self):
    self.knapsack.sort(key=lambda x: x.value)
    while (
        sum(i.weight for i in self.knapsack) > self.capacity and self.knapsack
    ):
      removed = self.knapsack.pop(0)
      self.waiting_list.append(removed)
    current_w = sum(i.weight for i in self.knapsack)
    if current_w == self.capacity or self.check_stop_condition():
      self.record_configuration()
      return self.step_13()

    def step_9_4_priority(item):
      is_med_or_large = item.group_type in ("medium", "large")
      is_low_density = item.density <= 1
      priority = 0 if (is_med_or_large and is_low_density) else 1
      return (priority, -item.weight)

    self.knapsack.sort(key=step_9_4_priority)

    for k_item in list(self.knapsack):
      if k_item not in self.knapsack:
        continue
      valid_waiting = [
          item for item in self.waiting_list if item not in self.knapsack
      ]
      branch_1 = sorted(valid_waiting, key=lambda x: x.value, reverse=True)
      branch_2 = sorted(valid_waiting, key=lambda x: x.density, reverse=True)
      bg1, bvl = self._build_challenge_group_skip_overweight(
          branch_1, k_item.weight
      )
      bg2, bv2 = self._build_challenge_group_skip_overweight(
          branch_2, k_item.weight
      )
      best_bg, best_bv = (bg1, bvl) if bvl > bv2 else (bg2, bv2)
      if best_bv > k_item.value:
        self.knapsack.remove(k_item)
        self.waiting_list.append(k_item)
        for bg_item in best_bg:
          if bg_item not in self.knapsack:
            self.knapsack.append(bg_item)
          if bg_item in self.waiting_list:
            self.waiting_list.remove(bg_item)
        self.record_configuration()

    self.record_configuration()
    return self.step_10()

  def step_10(self):
    while not self.check_stop_condition():
      current_w = sum(i.weight for i in self.knapsack)
      gap = self.capacity - current_w
      if gap <= 0:
        break
      valid_waiting = [
          item for item in self.waiting_list if item not in self.knapsack
      ]
      if not valid_waiting:
        break
      waiting_a = sorted(valid_waiting, key=lambda x: x.value, reverse=True)
      waiting_b = sorted(valid_waiting, key=lambda x: x.density, reverse=True)
      ga, va = self._build_challenge_group_skip_overweight(waiting_a, gap)
      gb, vb = self._build_challenge_group_skip_overweight(waiting_b, gap)
      chosen_group, best_v = (ga, va) if va > vb else (gb, vb)
      if not chosen_group or best_v == 0:
        break
      for item in chosen_group:
        if item not in self.knapsack:
          self.knapsack.append(item)
        if item in self.waiting_list:
          self.waiting_list.remove(item)
      self.record_configuration()
    return self.step_13()

  def step_13(self):
    if not self.configurations:
      self.record_configuration()
    best_config = max(self.configurations, key=lambda x: x[0])
    mapa_best_value, mapa_best_items = best_config[0], best_config[2]
    all_items = self.knapsack + self.waiting_list
    unique_items = list({item.id: item for item in all_items}.values())
    solver = KnapsackBranchAndBound(
        unique_items, self.capacity, mapa_best_value, mapa_best_items
    )
    optimal_value, optimal_items = solver.solve()
    optimal_weight = sum(i.weight for i in optimal_items)
    return optimal_value, optimal_weight, optimal_items


# --- 4. GIAO DIỆN WEB STREAMLIT ---
st.set_page_config(
    page_title="MAPA - Knapsack Solver", page_icon="🎒", layout="wide"
)

st.title("🎒 Hệ thống Tối ưu hóa Knapsack 0/1 - Thuật toán MAPA")
st.markdown(
    "Ứng dụng thực chiến giải quyết bài toán tối ưu hóa tổ hợp dựa trên khung"
    " đa chiến lược MAPA."
)

st.sidebar.header("⚙️ Cấu hình đầu vào")
capacity_input = st.sidebar.number_input(
    "Sức chứa của khay (Capacity)", min_value=1.0, value=50.0, step=1.0
)

items_text = st.sidebar.text_area(
    "Nhập danh sách vật phẩm (mỗi dòng: Trọng số, Giá trị):",
    "10, 60\n20, 100\n30, 120\n15, 60\n25, 90",
)

if st.sidebar.button("🚀 Chạy thuật toán MAPA"):
  try:
    items_data = []
    for line_num, line in enumerate(
        items_text.strip().split("\n"), start=1
    ):
      line = line.strip()
      if not line:
        continue
      # Hỗ trợ tách bằng dấu phẩy hoặc khoảng trắng/tab
      parts = [p.strip() for p in line.replace("\t", ",").split(",") if p.strip()]
      if len(parts) >= 2:
        w_str, v_str = parts[0], parts[1]
        w, v = float(w_str), float(v_str)
        if w <= 0 or v < 0:
          raise ValueError(
              f"Dòng {line_num}: Trọng số phải > 0 và Giá trị phải >= 0"
          )
        items_data.append((w_str, v_str))
      else:
        raise ValueError(
            f"Dòng {line_num} không đúng định dạng (cần 'Trọng số, Giá trị')"
        )

    if not items_data:
      st.error("Vui lòng nhập ít nhất một vật phẩm hợp lệ!")
    else:
      solver = AdvancedKnapsackSolver(items_data, capacity_input)

      start_time = time.time()
      optimal_value, optimal_weight, optimal_items = solver.run()
      end_time = time.time()
      elapsed_time = (end_time - start_time) * 1000

      st.success("✨ Đã chạy thuật toán thành công!")

      col1, col2, col3 = st.columns(3)
      col1.metric("Tổng giá trị tối ưu", f"{float(optimal_value)}")
      col2.metric("Tổng trọng số sử dụng", f"{float(optimal_weight)}")
      col3.metric("Thời gian thực thi", f"{elapsed_time:.2f} ms")

      st.markdown("### 📋 Chi tiết danh sách vật phẩm được chọn:")
      table_data = []
      for idx, item in enumerate(optimal_items):
        table_data.append({
            "STT": idx + 1,
            "ID Vật phẩm": item.id,
            "Trọng số (Weight)": float(item.weight),
            "Giá trị (Value)": float(item.value),
            "Mật độ (Density)": f"{float(item.density):.2f}",
        })

      st.table(table_data)

  except ValueError as ve:
    st.error(f"Lỗi định dạng dữ liệu đầu vào: {str(ve)}")
  except Exception as e:
    st.error(f"Đã có lỗi xảy ra trong quá trình thực thi: {str(e)}")
