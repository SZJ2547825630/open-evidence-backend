"""
脚本工具目录
"""


def longestConsecutive(nums) -> int:
    record_start, record_end = {}, {}
    max_length = 0
    for num in nums:
        if num not in record_end and num not in record_start:
            # 现有序列内不存在,判断能否作为旧序列的延续
            if num + 1 in record_start:
                record_start[num] = record_start[num + 1]
                record_end[record_start[num + 1]] = num
                if (record_start[num] - num) > max_length:
                    max_length = record_start[num] - num
            elif num - 1 in record_end:
                record_end[num] = record_end[num - 1]
                record_start[record_end[num - 1]] = num
                if (num - record_end[num]) > max_length:
                    max_length = num - record_end[num]
            else:  # 如果还无该序列
                record_end[num] = num
                record_start[num] = num
    for end,start in record_start.items():
        print(start,end)
    for start,end in record_start.items():
        while 1:
            if end+1 in record_start:
                record_start[start]=record_start[end+1]
                if record_start[start]-start>max_length:
                    max_length=record_start[start]-start
                start-=1
                if start in record_start:
                    end=record_start[start]
                else:
                    break
            else:
                break
    for end,start in record_start.items():
        print(start,end)

    return max_length+1

print(longestConsecutive([-4,-1,4,-5,1,-6,9,-6,0,2,2,7,0,9,-3,8,9,-2,-6,5,0,3,4,-2]))